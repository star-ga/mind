// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Hostile-input allocation bounds of the IR readers and the SSA verifiers.
//!
//! A counting allocator records, per thread, the largest single request and the
//! total bytes requested, so each check is deterministic and load-independent.

#![cfg(feature = "std-surface")]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use libmind::ir::{IRModule, Instr, ValueId, check_ssa_well_formed, verify_module};

struct Counting;

thread_local! {
    static LARGEST: Cell<usize> = const { Cell::new(0) };
    static TOTAL: Cell<usize> = const { Cell::new(0) };
}

fn record(size: usize) {
    let _ = LARGEST.try_with(|c| c.set(c.get().max(size)));
    let _ = TOTAL.try_with(|c| c.set(c.get().saturating_add(size)));
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Run `f` and return (largest single request, total bytes requested) on this thread.
fn measure<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    LARGEST.with(|c| c.set(0));
    TOTAL.with(|c| c.set(0));
    let out = f();
    (out, LARGEST.with(Cell::get), TOTAL.with(Cell::get))
}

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

// ── D1-04: a MIC-B count reserves nothing before its elements arrive ─────────

#[test]
fn micb_count_reserves_no_memory_before_its_elements_arrive() {
    // 0 strings, 0 symbols, 0 types, then 16,000,000 claimed values and EOF.
    let bomb: [u8; 12] = [
        0x4d, 0x49, 0x43, 0x42, 0x02, 0x00, 0x00, 0x00, 0x80, 0xc8, 0xd0, 0x07,
    ];
    let (result, largest, _) =
        measure(|| libmind::ir::compact::v2::parse_micb(&mut &bomb[..]).is_err());
    assert!(result, "a truncated MIC-B stream must be refused");
    assert!(
        largest < 1 << 20,
        "a 12-byte MIC-B input reserved {largest} bytes in one request"
    );
}

// ── wire-8 (a): TypeAnn containers do not reserve the whole input per frame ──

/// A mic@3 v2 body whose one repr(C) struct field is `depth` nested tuples, each
/// declaring `claim` elements, padded with bytes that are no TypeAnn tag.
fn type_ann_bomb(depth: usize, claim: u64, padded_len: usize) -> Vec<u8> {
    let mut b = b"MIC3".to_vec();
    b.push(2);
    b.extend_from_slice(&[1, 1, b'S']); // one string: "S"
    b.extend_from_slice(&[0, 0, 0]); // next_id, exports, instructions
    b.extend_from_slice(&[0, 0, 1, 0, 1]); // struct_defs, const_array_defs, 1 repr_c "S", 1 field
    for _ in 0..depth {
        b.push(0x0E); // Tuple
        uleb(claim, &mut b);
    }
    b.push(0x01); // ScalarI32, then the claimed second element is padding
    b.resize(padded_len, 0xFF);
    b
}

#[test]
fn type_ann_containers_reserve_a_bounded_prefix_per_frame() {
    let len = 1 << 20;
    let bomb = type_ann_bomb(8, len as u64, len);
    let (result, largest, _) = measure(|| libmind::ir::compact::parse_mic3_prefix(&bomb).is_err());
    assert!(result, "a truncated TypeAnn nest must be refused");
    assert!(
        largest < 1 << 20,
        "a {len}-byte TypeAnn nest reserved {largest} bytes in one request"
    );
}

// ── wire-2: the SSA verifiers do not copy the scope per region ───────────────

/// `n` constants then `n` empty top-level `While` (kind `w`) or `If` (kind `i`).
fn flat_regions(kind: char, n: usize) -> IRModule {
    let mut m = IRModule::new();
    for i in 0..n {
        m.instrs.push(Instr::ConstI64(ValueId(i), 0));
    }
    for j in 0..n {
        m.instrs.push(if kind == 'w' {
            Instr::While {
                cond_id: ValueId(0),
                cond_instrs: vec![],
                body: vec![],
                live_vars: vec![],
                init_ids: vec![],
                exit_ids: vec![],
            }
        } else {
            Instr::If {
                cond_id: ValueId(0),
                cond_instrs: vec![],
                then_instrs: vec![],
                then_result: ValueId(0),
                else_instrs: vec![],
                else_result: ValueId(0),
                dst: ValueId(n + j),
                branch_bindings: vec![],
                merges: vec![],
            }
        });
    }
    m.instrs.push(Instr::Output(ValueId(0)));
    m.next_id = 2 * n + 1;
    m
}

/// The same regions nested one level inside a `Region`, so the nested-stream
/// walkers (`check_ssa_stream` / `validate_ssa_stream`) see every region.
fn nested_regions(kind: char, n: usize) -> IRModule {
    let mut flat = flat_regions(kind, n);
    let output = flat.instrs.pop();
    let body = std::mem::take(&mut flat.instrs);
    flat.instrs.push(Instr::Region {
        body,
        result: ValueId(0),
        enter_id: ValueId(2 * n + 1),
        exit_id: ValueId(2 * n + 2),
        alloc_ids: vec![],
    });
    flat.instrs.extend(output);
    flat.next_id = 2 * n + 3;
    flat
}

fn verify_bytes(m: &IRModule) -> usize {
    let (ssa, _, ssa_bytes) = measure(|| check_ssa_well_formed(m));
    assert!(
        ssa.is_ok(),
        "control module must be SSA well-formed: {ssa:?}"
    );
    let (ver, _, ver_bytes) = measure(|| verify_module(m));
    assert!(ver.is_ok(), "control module must verify: {ver:?}");
    ssa_bytes.max(ver_bytes)
}

#[test]
fn ssa_verifier_work_grows_linearly_in_regions() {
    for build in [flat_regions as fn(char, usize) -> IRModule, nested_regions] {
        for kind in ['w', 'i'] {
            let small = verify_bytes(&build(kind, 500)).max(1);
            let large = verify_bytes(&build(kind, 2000));
            // 4x the regions: a per-region scope copy costs 16x, a shared scope ~4x.
            assert!(
                large <= 6 * small,
                "kind {kind}: 500 regions allocated {small} B, 2000 allocated {large} B"
            );
        }
    }
}
