// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Tests that pin a copy of a part of the intrinsic table: a forward in another std module, and the
//! name list of a tool written in MIND.

use super::*;

/// The four affinity names of `std.iouring` are its forwards into `std.cpu_affinity`. A public
/// function of `std.iouring` whose body reaches a World function of `std.cpu_affinity` is a row, so
/// a new forward without a row fails here, and no other public function of it is a row. The other
/// World-reaching functions of `std.iouring` (a raw `syscall`) are NOT rows yet, so this scan
/// follows `std.cpu_affinity` only. Two-sided, and a scan that found no forward fails rather than
/// passing vacuously.
#[cfg(feature = "std-surface")]
#[test]
fn std_iouring_rows_are_its_forwards_into_std_cpu_affinity() {
    let src = include_str!("../../../std/iouring.mind");
    let (mut forwards, others) = public_reach("std.iouring", src, &|c| {
        crate::std_qualified::is_row("std.cpu_affinity", c)
    });
    forwards.sort();
    assert_eq!(
        forwards,
        [
            "io_reactor_affinity_has",
            "io_reactor_affinity_mask",
            "io_reactor_pin_cpu",
            "io_reactor_pin_demo",
        ],
        "the std.iouring forwards into std.cpu_affinity changed"
    );
    for f in &forwards {
        assert!(
            crate::std_qualified::is_row("std.iouring", f),
            "std.iouring: `{f}` calls a World function of std.cpu_affinity but is not a \
             qualified row, so a caller of it is attested deterministic"
        );
        assert!(
            !callee_is_nondeterministic(f),
            "std.iouring: `{f}` is classified by its bare name, so a user function \
             of that spelling is refused"
        );
    }
    assert!(!others.is_empty(), "vacuous scan: no other public function");
    for f in &others {
        assert!(
            !crate::std_qualified::is_row("std.iouring", f),
            "std.iouring: `{f}` does not reach std.cpu_affinity but is a row"
        );
    }
}

/// The pure-MIND mic@3 reader holds a copy of the names and arities of this table
/// (`tools/mic3_reader/m3r_calls.mind`), because it checks the calls of an artifact without this
/// compiler. The copy equals the `__mind_` rows of the table in both directions: `ir/verify_calls.rs`
/// judges the argument count of these names only, so another row has no count the reader could check.
#[test]
fn the_mic3_reader_copy_equals_the_intrinsic_table() {
    let copy = include_str!("../../../tools/mic3_reader/m3r_calls.mind");
    let mut rows: Vec<(String, usize)> = Vec::new();
    for part in copy.split("if m3r_listed(p, n, \"").skip(1) {
        let (names, rest) = part.split_once('"').expect("a list ends");
        let (_, rest) = rest.split_once("return ").expect("a list has a count");
        let arity = rest.split(';').next().and_then(|n| n.parse().ok());
        let arity = arity.unwrap_or_else(|| panic!("a count is a number: {rest:.20}"));
        rows.extend(names.split(' ').map(|n| (format!("__mind_{n}"), arity)));
    }
    let mut table: Vec<(String, usize)> = STD_SURFACE_INTRINSICS
        .iter()
        .filter(|spec| spec.physical_name.starts_with("__mind_"))
        .map(|spec| (spec.physical_name.to_string(), spec.arity))
        .collect();
    rows.sort();
    table.sort();
    assert!(
        table.len() > 100,
        "vacuous: the table has {} rows",
        table.len()
    );
    assert_eq!(
        rows, table,
        "tools/mic3_reader/m3r_calls.mind differs from the intrinsic table"
    );
}
