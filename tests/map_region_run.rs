// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `m.insert(k, v)` and `s.add(x)` as statements inside a `region`.
//!
//! An insert gives a new header back. Outside of a region the lowering writes it to the name; in
//! a region each insert was lost with no message, for a map of the region and for an outer one.
//!
//! A form of `INNER` and `OUTER` runs two times, as it is and with a plain block in the place of
//! each region, and both programs give the same number. `fill()` makes 200 records after the
//! region, so only a value that stays keeps its bytes.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test map_region_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_build;
use common::region_forms::{
    CHANGED_SINCE, DECLS, Form, INNER, LOOPS, OUTER, REGION_ESCAPE, assert_refused_codes,
};
use libmind::ir::{IRModule, Instr, IrVerifyError, ValueId, check_ssa_well_formed, verify_module};
use libmind::pipeline::{CompileOptions, compile_source};

/// `score()` is 1 when the form returns `want`.
fn program(body: &str, want: i64) -> String {
    format!(
        "{DECLS}fn form() -> i64 {{\n {body}\n}}\nfn score() -> i64 {{\n \
         if form() == {want} {{ return 1 }}\n return 0\n}}\n"
    )
}

fn assert_kept(group: &str, forms: &[Form]) {
    for (name, body, want) in forms {
        assert_build(
            &format!("map_region_{group}_{name}"),
            &program(body, *want),
            &[],
            1,
        );
    }
}

fn assert_twins(group: &str, forms: &[Form]) {
    assert_kept(group, forms);
    for (name, body, want) in forms {
        let block = program(body, *want).replace("region {", "{");
        assert_build(&format!("map_region_{group}_{name}_block"), &block, &[], 1);
    }
}

/// The program reads the value of the region beside the map.
const VALUES: &[Form] = &[
    (
        "let",
        "let mut m = mk()\n let r: i64 = region { m.insert(1, 7)\n m.length }\n let z: i64 = fill()\n return m.length * 100 + r + z",
        101,
    ),
    (
        "string",
        "let mut m = mk()\n let g: string = region { m.insert(1, 7)\n \"abc\" }\n let z: i64 = fill()\n return m.length * 100 + string_len(g) + z",
        103,
    ),
    (
        "operand",
        "let mut m = mk()\n let r: i64 = 2 + region { m.insert(1, 7)\n 5 }\n return m.length * 100 + r",
        107,
    ),
    (
        "condition",
        "let mut m = mk()\n let mut r: i64 = 0\n if region { m.insert(1, 7)\n m.length } == 1 { r = 5 }\n return m.length * 100 + r",
        105,
    ),
    (
        "arm",
        "let mut m = mk()\n let r: i64 = 0\n match r { 0 => region { m.insert(1, 7) }, _ => region { m.insert(1, 8) }, }\n return m.length * 100 + m.get(1)",
        107,
    ),
    (
        "end_of_a_branch",
        "let mut m = mk()\n let r: i64 = 0\n let q: i64 = if r == 0 { region { m.insert(1, 7)\n 6 } } else { 7 }\n return m.length * 100 + q",
        106,
    ),
    // The `let` of the block hides the outer map after the insert.
    (
        "let_of_the_same_name",
        "let mut m = mk()\n let mut r: i64 = 0\n if r == 0 { let m: i64 = region { m.insert(1, 7)\n 5 }\n r = m }\n return m.length * 100 + r",
        105,
    ),
    (
        "same_name",
        "let mut m = mk()\n m = region { m.insert(1, 7)\n m }\n return m.length * 100 + m.get(1)",
        107,
    ),
    (
        "in_a_loop",
        "let mut m = mk()\n let mut r: i64 = 0\n for i in 0..3 { let q: i64 = region { m.insert(i, i)\n r = r + 1\n m.length }\n r = r + q * 10 }\n return m.length * 100 + r",
        363,
    ),
    (
        "map",
        "let g: map<i64, i64> = region { let mut m = mk()\n m.insert(1, 7)\n m }\n let z: i64 = fill()\n return g.length * 100 + g.get(1) + z",
        107,
    ),
];

/// Beside an insert that nothing reads, or none. `same_key` gave 10: an insert puts its value in
/// the place of the old one.
const RIGHT_BEFORE: &[Form] = &[
    (
        "own_insert",
        "let mut r: i64 = 0\n region { let o: Own = Own { n: 0 }\n o.insert(2, 3)\n r = o.n }\n return r",
        6,
    ),
    (
        "own_insert_outer",
        "let o: Own = Own { n: 0 }\n region { o.insert(2, 3) }\n return o.n",
        6,
    ),
    (
        "read_only",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n m.insert(1, 7)\n region { r = m.length * 100 + m.get(1) }\n return r",
        107,
    ),
    (
        "unread",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { m.insert(1, 7)\n r = 5 }\n return r",
        5,
    ),
    (
        "unread_value",
        "let mut m = mk()\n let q: i64 = region { m.insert(1, 7)\n 5 }\n return q + 2",
        7,
    ),
    (
        "unread_result",
        "let mut m = mk()\n return region { m.insert(1, 7)\n 5 }",
        5,
    ),
    (
        "other_key",
        "let mut m: map<i64, i64> = {1: 10}\n let mut r: i64 = 0\n region { m.insert(2, 20)\n r = 5 }\n return m.get(1) + r",
        15,
    ),
    (
        "value_of_the_insert",
        "let mut m: map<i64, i64> = {}\n let mut r: i64 = 0\n region { let n: map<i64, i64> = m.insert(1, 7)\n r = n.length * 100 + 1 }\n return r",
        101,
    ),
    (
        "push",
        "let mut a: array<i64> = []\n let mut r: i64 = 0\n region { a.push(7)\n r = 100 }\n return a.length * 7 + r",
        107,
    ),
    (
        "unread_record",
        "let mut m: map<i64, P> = {}\n let mut r: i64 = 0\n region { m.insert(1, P { x: 7 })\n r = 5 }\n return r",
        5,
    ),
    (
        "unread_record_twice",
        "let mut m: map<i64, P> = {}\n let mut r: i64 = 0\n m.insert(0, P { x: 1 })\n for i in 0..5 { region { let p: P = P { x: i }\n m.insert(i, p)\n r = r + 1 } }\n return r",
        5,
    ),
    (
        "unread_record_of_the_region",
        "let mut r: i64 = 0\n region { let mut m: map<i64, P> = {}\n m.insert(1, P { x: 7 })\n r = 5 }\n return r",
        5,
    ),
    (
        "record_by_an_assignment",
        "let mut r: i64 = 0\n region { let mut m: map<i64, P> = {}\n m = m.insert(1, P { x: 7 })\n let p: P = m.get(1)\n r = m.length * 100 + p.x }\n return r",
        107,
    ),
    (
        "record_under_another_key",
        "let mut m: map<i64, P> = {1: P { x: 3 }}\n let mut r: i64 = 0\n region { m.insert(2, P { x: 7 })\n r = 5 }\n let z: i64 = fill()\n let p: P = m.get(1)\n return p.x + r + z",
        8,
    ),
    (
        "record_alone_under_another_key",
        "let mut m: map<i64, P> = {1: P { x: 3 }}\n region { m.insert(2, P { x: 7 }) }\n let p: P = m.get(1)\n return p.x",
        3,
    ),
    (
        "unread_field",
        "let o: Recs = Recs { ps: {}, n: 0 }\n let mut r: i64 = 0\n region { o.ps.insert(1, P { x: 7 })\n r = 5 }\n return r",
        5,
    ),
    (
        "other_field",
        "let o: Recs = Recs { ps: {}, n: 3 }\n let mut r: i64 = 0\n region { o.ps.insert(1, P { x: 7 })\n r = 5 }\n return r + o.n",
        8,
    ),
    (
        "read_before_the_region",
        "let mut m: map<i64, P> = {}\n let a: i64 = m.length\n let mut r: i64 = 0\n region { m.insert(1, P { x: 7 })\n r = 5 }\n return a + r",
        5,
    ),
    // The argument changes the same map: both inserts stay.
    (
        "argument_that_inserts",
        "let o = bag()\n region { o.ids.insert(1, put(o)) }\n return o.ids.get(2) * 10 + 5",
        75,
    ),
];

/// The region makes the record that an older map keeps, and the program reads it after the region.
const RECORDS: &[Form] = &[
    (
        "struct",
        "let mut m: map<i64, P> = {}\n region { m.insert(1, P { x: 7 }) }\n let z: i64 = fill()\n let h: P = m.get(1)\n return m.length * 100 + h.x + z",
        107,
    ),
    (
        "name",
        "let mut m: map<i64, P> = {}\n region { let p: P = P { x: 7 }\n m.insert(1, p) }\n let z: i64 = fill()\n let h: P = m.get(1)\n return m.length * 100 + h.x + z",
        107,
    ),
    (
        "through_a_call",
        "let mut m: map<i64, P> = {}\n region { m.insert(1, same(P { x: 7 })) }\n let z: i64 = fill()\n let h: P = m.get(1)\n return m.length * 100 + h.x + z",
        107,
    ),
    (
        "tuple",
        "let mut m: map<i64, (i64, i64)> = {}\n region { m.insert(1, (7, 8)) }\n let z: i64 = fill()\n let t: (i64, i64) = m.get(1)\n return m.length * 100 + t.0 + z",
        107,
    ),
    (
        "enum",
        "let mut m: map<i64, E> = {}\n region { m.insert(1, E::A(7)) }\n return m.length * 100",
        100,
    ),
    (
        "field",
        "let mut o: Recs = Recs { ps: {}, n: 0 }\n region { o.ps.insert(1, P { x: 7 }) }\n let z: i64 = fill()\n let h: P = o.ps.get(1)\n return o.ps.length * 100 + h.x + z",
        107,
    ),
    (
        "outer_region",
        "let mut r: i64 = 0\n region { let mut m: map<i64, P> = {}\n region { m.insert(1, P { x: 7 }) }\n let z: i64 = fill()\n let h: P = m.get(1)\n r = m.length * 100 + h.x + z }\n return r",
        107,
    ),
    (
        "map_leaves",
        "let g: map<i64, P> = region { let mut m = recs()\n m.insert(1, P { x: 7 })\n m }\n let z: i64 = fill()\n let h: P = g.get(1)\n return g.length * 100 + h.x + z",
        107,
    ),
    (
        "map_handed_out",
        "let mut g: map<i64, P> = {}\n region { let mut m: map<i64, P> = {}\n m.insert(1, P { x: 7 })\n g = m }\n let z: i64 = fill()\n let h: P = g.get(1)\n return g.length * 100 + h.x + z",
        107,
    ),
];

/// A record that leaves a region by an assignment: the check refuses it. The number is what the
/// lowering gives.
const REFUSED_RECORDS: &[Form] = &[(
    "assigned_name",
    "let mut m: map<i64, P> = {}\n let mut p: P = P { x: 1 }\n region { p = P { x: 7 }\n m.insert(1, p) }\n let z: i64 = fill()\n let h: P = m.get(1)\n return m.length * 100 + h.x + z",
    // 107: kept by the lowering, in force when the check knows it.
    107,
)];

#[test]
fn an_insert_in_a_map_of_the_region_is_kept() {
    assert_twins("inner", INNER);
}

#[test]
fn an_insert_in_an_outer_map_is_kept_after_the_region() {
    assert_twins("outer", OUTER);
}

#[test]
fn an_insert_changes_the_map_for_each_name_of_it() {
    assert_twins("changed", CHANGED_SINCE);
}

#[test]
fn an_insert_beside_the_value_of_the_region_is_kept() {
    assert_kept("value", VALUES);
}

#[test]
fn a_program_that_was_right_still_builds() {
    assert_kept("before", RIGHT_BEFORE);
}

#[test]
fn a_record_that_an_older_map_keeps_stays() {
    assert_twins("records", RECORDS);
    for (name, body, want) in REFUSED_RECORDS {
        assert_refused_codes(name, &program(body, *want), REGION_ESCAPE);
        // With a plain block in the place of the region the program still runs.
        let block = program(body, *want).replace("region {", "{");
        assert_build(&format!("map_region_records_{name}_block"), &block, &[], 1);
    }
}

#[test]
fn a_region_in_a_loop_gives_its_values_to_the_next_round() {
    assert_twins("loops", LOOPS);
}

/// The front of the compiler with the check of the IR (E3001), without a build: all forms at once.
#[test]
fn the_ir_of_each_form_is_well_formed() {
    let forms = [
        INNER,
        OUTER,
        LOOPS,
        VALUES,
        RIGHT_BEFORE,
        CHANGED_SINCE,
        RECORDS,
    ]
    .concat();
    let refused: Vec<String> = forms
        .iter()
        .filter_map(|(name, body, want)| {
            let compiled = compile_source(&program(body, *want), &CompileOptions::default());
            compiled.err().map(|error| format!("{name}: {error}"))
        })
        .collect();
    assert!(refused.is_empty(), "{}", refused.join("\n"));
}

/// A loop around a region with one `if`. The `if` gives %6 for `x`, and %3 stays in its branch;
/// the next round of the loop takes `carried`.
fn loop_around(enter: usize, exit: usize, carried: usize) -> IRModule {
    let id = ValueId;
    let branch = Instr::If {
        cond_id: id(2),
        cond_instrs: vec![Instr::ConstI64(id(2), 1)],
        then_instrs: vec![Instr::ConstI64(id(3), 7)],
        then_result: id(3),
        else_instrs: vec![Instr::ConstI64(id(4), 0)],
        else_result: id(4),
        dst: id(5),
        branch_bindings: vec![("x".to_string(), id(6))],
        merges: vec![(id(6), id(3), id(0))],
    };
    let region = Instr::Region {
        body: vec![branch],
        result: id(5),
        enter_id: id(enter),
        exit_id: id(exit),
        alloc_ids: vec![],
    };
    let mut module = IRModule::new();
    module.instrs = vec![
        Instr::ConstI64(id(0), 0),
        Instr::While {
            cond_id: id(1),
            cond_instrs: vec![Instr::ConstI64(id(1), 0)],
            body: vec![region],
            live_vars: vec![("x".to_string(), id(carried))],
            init_ids: vec![id(0)],
            exit_ids: vec![id(9)],
        },
        Instr::Output(id(9)),
    ];
    module.next_id = 10;
    module
}

#[test]
fn only_an_exit_of_the_region_goes_on_with_the_loop() {
    let verified = |module: &IRModule| (verify_module(module), check_ssa_well_formed(module));
    let (build, artifact) = verified(&loop_around(8, 7, 6));
    assert_eq!(build, Ok(()));
    assert!(artifact.is_ok(), "{artifact:?}");
    // The exits do not leave this region, and a value of a branch leaves no region.
    for (enter, exit, carried) in [(7, 8, 6), (8, 7, 3)] {
        let (build, artifact) = verified(&loop_around(enter, exit, carried));
        let value = ValueId(carried);
        let instr_index = 0;
        assert_eq!(
            build,
            Err(IrVerifyError::UseBeforeDefinition { value, instr_index })
        );
        assert_eq!(artifact.expect_err("no such value").value, value);
    }
}
