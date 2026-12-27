// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A value that goes into a list, a set or a map is of the kind of the declared element or key:
//! by a method, a call of std, an index assignment or a literal. A value of another kind is
//! E2001 under `mindc check`, `mindc build` and `mindc test`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{
    assert_both, assert_build, assert_refused, assert_wrong_program, check, eval_passes,
};

/// What the message says of a value of another kind.
const KIND: &str = "in this collection, and this is";

/// `(name, program)`: each one is refused.
const REFUSED: &[(&str, &str)] = &[
    // Nothing but the store itself asks for the check of these three.
    (
        "push_into_an_empty_list",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = []; v.push(Some(43)); let t = v[0]; return t.0; }"#,
    ),
    (
        "vec_push_alone",
        r#"import std.vec; fn score() -> i64 { let mut v: array<(i64,)> = []; let w = vec_push(v, Some(43)); return 0; }"#,
    ),
    (
        "list_literal_alone",
        r#"fn score() -> i64 { let v: array<(i64,)> = [Some(43)]; return 0; }"#,
    ),
    (
        "push_option",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.push(Some(43)); return 0; }"#,
    ),
    (
        "set_option",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.set(0, Some(43)); return 0; }"#,
    ),
    (
        "insert_option",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.insert(0, Some(43)); return 0; }"#,
    ),
    (
        "set_add_option",
        r#"fn score() -> i64 { let mut s: set<(i64,)> = {}; s.add(Some(43)); return 0; }"#,
    ),
    (
        "set_insert_option",
        r#"fn score() -> i64 { let mut s: set<(i64,)> = {}; s.insert(Some(43)); return 0; }"#,
    ),
    (
        "map_value",
        r#"fn score() -> i64 { let mut m: map<i64, (i64,)> = {}; m.insert(1, Some(43)); return 0; }"#,
    ),
    (
        "map_key",
        r#"fn score() -> i64 { let mut m: map<(i64,), i64> = {}; m.insert(Some(43), 1); return 0; }"#,
    ),
    (
        "map_index",
        r#"fn score() -> i64 { let mut m: map<i64, (i64,)> = {}; m[1] = Some(43); return 0; }"#,
    ),
    (
        "index",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v[0] = Some(43); return 0; }"#,
    ),
    (
        "field",
        r#"struct R { items: array<(i64,)> }
fn score() -> i64 { let mut r: R = R { items: [] }; r.items.push(Some(43)); return 0; }"#,
    ),
    (
        "parameter",
        r#"fn add(v: array<(i64,)>) -> i64 { v.push(Some(43)); return 0; }
fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; return add(v); }"#,
    ),
    (
        "list_in_list",
        r#"fn score() -> i64 { let mut v: array<array<(i64,)>> = [[]]; v[0].push(Some(43)); return 0; }"#,
    ),
    (
        "list_in_map",
        r#"fn score() -> i64 { let mut m: map<i64, array<(i64,)>> = {}; m[1].push(Some(43)); return 0; }"#,
    ),
    (
        "list_in_tuple",
        r#"fn score() -> i64 { let t: (array<(i64,)>, i64) = ([], 1); t.0.push(Some(43)); return 0; }"#,
    ),
    (
        "list_of_call",
        r#"fn mk() -> array<(i64,)> { let v: array<(i64,)> = []; return v; }
fn score() -> i64 { mk().push(Some(43)); return 0; }"#,
    ),
    (
        "local_of_call",
        r#"fn mk() -> array<(i64,)> { let v: array<(i64,)> = []; return v; }
fn score() -> i64 { let v = mk(); v.push(Some(43)); return 0; }"#,
    ),
    (
        "literal",
        r#"fn score() -> i64 { let v: array<(i64,)> = [Some(43)]; return 0; }"#,
    ),
    (
        "literal_in_literal",
        r#"fn score() -> i64 { let v: array<array<(i64,)>> = [[Some(43)]]; return 0; }"#,
    ),
    (
        "literal_in_field",
        r#"struct R { items: array<(i64,)> }
fn score() -> i64 { let r: R = R { items: [Some(43)] }; return 0; }"#,
    ),
    (
        "literal_argument",
        r#"fn len(v: array<(i64,)>) -> i64 { return v.length; }
fn score() -> i64 { return len([Some(43)]); }"#,
    ),
    (
        "vec_method",
        r#"fn score() -> i64 { let mut v: Vec<(i64,)> = vec_new(); v.push(Some(43)); return 0; }"#,
    ),
    (
        "number_for_record",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<P> = []; v.push(43); return 0; }"#,
    ),
    (
        "number_for_tuple",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.push(43); return 0; }"#,
    ),
    (
        "literal_number",
        r#"fn score() -> i64 { let v: array<(i64,)> = [43]; return 0; }"#,
    ),
    (
        "number_for_text",
        r#"fn score() -> i64 { let mut v: array<string> = []; v.push(3); return 0; }"#,
    ),
    (
        "text_for_record",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<P> = []; v.push("ab"); return 0; }"#,
    ),
    (
        "record_for_tuple",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.push(P { x: 1 }); return 0; }"#,
    ),
    (
        "tuple_length",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.push((1, 2)); return 0; }"#,
    ),
    (
        "tuple_for_option",
        r#"fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push((43,)); return 0; }"#,
    ),
    (
        "list_for_element",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; v.push([43]); return 0; }"#,
    ),
    (
        "element_for_list",
        r#"fn score() -> i64 { let mut v: array<array<i64>> = []; v.push((43, 44)); return 0; }"#,
    ),
    (
        "from_a_name",
        r#"fn score() -> i64 { let o = Some(43); let mut v: array<(i64,)> = []; v.push(o); return 0; }"#,
    ),
];

/// `(name, program, score)`: each one is right and stays so.
const RIGHT: &[(&str, &str, i64)] = &[
    (
        "tuple_index",
        r#"fn score() -> i64 { let mut v: array<(i64, i64)> = [(1, 2)]; v[0] = (3, 4); let t: (i64, i64) = v[0]; return t.1; }"#,
        4,
    ),
    (
        "record_push",
        r#"struct P { x: i64 } fn score() -> i64 { let mut v: array<P> = []; v.push(P { x: 5 }); let p: P = v[0]; return p.x; }"#,
        5,
    ),
    (
        "options",
        r#"fn score() -> i64 { let mut v: array<Option<i64>> = []; v.push(Some(3)); v.push(None); return v.length; }"#,
        2,
    ),
    (
        "results",
        r#"fn score() -> i64 { let mut v: array<Result<i64, i64>> = [Ok(1)]; v[0] = Err(2); return v.length; }"#,
        1,
    ),
    (
        "plain_enum",
        r#"enum E { A, B } fn score() -> i64 { let mut v: array<E> = [E::A]; v[0] = E::B; return v.length; }"#,
        1,
    ),
    (
        "enum_variants",
        r#"enum S { D, C(i64) } fn score() -> i64 { let mut v: array<S> = [S::D]; v[0] = S::C(3); return v.length; }"#,
        1,
    ),
    (
        "local_of_call",
        r#"struct P { x: i64 } fn mk() -> array<P> { let v: array<P> = []; return v; } fn score() -> i64 { let v = mk(); v.push(P { x: 2 }); let p: P = v[0]; return p.x; }"#,
        2,
    ),
    (
        "field_push",
        r#"struct R { items: array<(i64, i64)> } fn score() -> i64 { let mut r: R = R { items: [] }; r.items.push((1, 2)); let t: (i64, i64) = r.items[0]; return t.1; }"#,
        2,
    ),
    (
        "parameter_push",
        r#"struct P { x: i64 } fn add(v: array<P>, p: P) -> i64 { v.push(p); return v.length; } fn score() -> i64 { let mut v: array<P> = []; return add(v, P { x: 1 }); }"#,
        1,
    ),
    (
        "computed_number",
        r#"struct P { x: i64 } fn score() -> i64 { let mut v: array<i64> = []; let p: P = P { x: 1 }; let n: i64 = 4; v.push(n); return v.length; }"#,
        1,
    ),
];

/// `(name, program)`: another record in a list of records, and a number, which is no record.
const NO_RECORD: &[(&str, &str)] = &[
    (
        "record_same_fields",
        r#"struct P { x: i64 } struct Q { x: i64 } fn score() -> i64 { let mut v: array<P> = [P { x: 1 }]; v[0] = Q { x: 4 }; let p: P = v[0]; return p.x; }"#,
    ),
    (
        "record_more_fields",
        r#"struct P { x: i64 } struct Q { x: i64, y: i64 } fn score() -> i64 { let v: array<P> = [Q { x: 6, y: 2 }]; let p: P = v[0]; return p.x; }"#,
    ),
    (
        "null_record",
        r#"struct P { x: i64 } fn score() -> i64 { let v: array<P> = [0]; return v.length; }"#,
    ),
    (
        "computed_handle",
        r#"struct P { x: i64 } fn score() -> i64 { let h: i64 = 0; let mut v: array<P> = []; v.push(h); return v.length; }"#,
    ),
    (
        "negative_mark_push",
        r#"const NIL: i64 = -1; struct P { x: i64 } fn score() -> i64 { let mut v: array<P> = []; v.push(NIL); v.push(-1); return v.length; }"#,
    ),
    (
        "negative_mark_index",
        r#"struct P { x: i64 } fn score() -> i64 { let mut v: array<P> = [P { x: 1 }]; v[0] = -1; return v.length; }"#,
    ),
];

#[test]
fn a_list_of_records_takes_only_that_record() {
    for (name, program) in NO_RECORD {
        assert_wrong_program(&format!("kind_record_{name}"), program, &[], "E2001");
    }
}

/// As [`RIGHT`], for the sets and maps that `mindc test` does not run.
const BUILT: &[(&str, &str, i64)] = &[
    (
        "set_of_tuples",
        r#"fn score() -> i64 { let mut s: set<(i64, i64)> = {(1, 2)}; return 1; }"#,
        1,
    ),
    (
        "map_record",
        r#"struct P { x: i64 } fn score() -> i64 { let mut m: map<i64, P> = {}; m.insert(1, P { x: 9 }); let p: P = m.get(1); return p.x; }"#,
        9,
    ),
    (
        "from_the_map",
        r#"struct P { x: i64 } fn score() -> i64 { let mut m: map<i64, P> = {}; m.insert(1, P { x: 9 }); let p: P = m.get(1); let mut v: array<P> = []; v.push(p); v.push(m.get(1)); return v.length; }"#,
        2,
    ),
    (
        "empty_map",
        r#"fn score() -> i64 { let mut v: array<map<i64, i64>> = []; v.push({}); return v.length; }"#,
        1,
    ),
    (
        "empty_set",
        r#"fn score() -> i64 { let mut v: array<set<i64>> = [{}]; let s: set<i64> = {}; v.push(s); return v.length; }"#,
        2,
    ),
    (
        "tuple_set",
        r#"fn score() -> i64 { let mut v: array<(i64,)> = [(1,)]; let t: (i64,) = (5,); v.set(0, t); let u: (i64,) = v[0]; return u.0; }"#,
        5,
    ),
];

#[test]
fn a_value_of_another_kind_is_refused() {
    for (name, program) in REFUSED {
        let (status, log) = check(&format!("kind_check_{name}"), program, &[]);
        assert_eq!(status, 1, "{name}:\n{log}");
        assert!(
            log.contains("E2001") && log.contains(KIND),
            "{name}:\n{log}"
        );
        assert_refused(
            &format!("kind_build_{name}"),
            program,
            &[],
            &["E2001", KIND],
        );
        let (ok, log) = eval_passes(&format!("kind_test_{name}"), program, &[], 0);
        assert!(!ok && log.contains(KIND), "{name}:\n{log}");
    }
}

const HELD: &str = "handle of the text";

/// `(name, program, needle, score)`: each one is built and warned with the needle; `HELD`: of a text.
const WARNED: &[(&str, &str, &str, i64)] = &[
    (
        "bytes_for_text",
        r#"fn score() -> i64 { let b: array<u8> = [65, 66]; let mut v: array<string> = []; v.push(b); return v.length; }"#,
        KIND,
        1,
    ),
    (
        "text_in_an_i64_part",
        r#"fn score() -> i64 { let mut v: array<(i64, i64)> = []; v.push(("a", 2)); return v.length; }"#,
        HELD,
        1,
    ),
    (
        "text_by_a_call_of_std",
        r#"fn score() -> i64 { let mut v: array<i64> = []; v = vec_push(v, "a"); return v.length; }"#,
        HELD,
        1,
    ),
];

#[test]
fn a_value_that_may_be_read_wrongly_gets_a_warning() {
    for (name, program, needle, score) in WARNED {
        let (status, log) = check(&format!("kind_warn_check_{name}"), program, &[]);
        assert_eq!(status, 0, "{name}:\n{log}");
        assert!(log.contains(needle), "{name}:\n{log}");
        assert_build(&format!("kind_warned_{name}"), program, &[], *score);
    }
}

/// Each one has a text that gets a warning and, at the same place, a part that is refused.
const BOTH: &[(&str, &str)] = &[
    (
        "text_and_a_number_of_no_variant",
        r#"enum E { P, Q }
fn score() -> i64 { let mut v: array<(i64, E)> = []; v.push(("a", 99)); return v.length; }"#,
    ),
    (
        "text_and_a_record_in_a_bool",
        r#"struct P { x: i64 }
fn score() -> i64 { let mut v: array<(i64, bool)> = []; v.push(("a", P { x: 1 })); return v.length; }"#,
    ),
];

#[test]
fn a_warning_hides_no_refusal() {
    for (name, program) in BOTH {
        let (status, log) = check(&format!("kind_both_check_{name}"), program, &[]);
        assert!(status == 1 && log.contains("E2001"), "{name}:\n{log}");
        assert_refused(&format!("kind_both_build_{name}"), program, &[], &["E2001"]);
        let (ok, log) = eval_passes(&format!("kind_both_test_{name}"), program, &[], 1);
        assert!(!ok && log.contains("expected a"), "{name}:\n{log}");
    }
}

#[test]
fn the_refusal_names_the_place_of_the_value() {
    let program = "fn score() -> i64 {\n    let mut v: array<(i64,)> = [];\n    \
                   v.push(Some(43));\n    return 0;\n}";
    let (_, log) = check("kind_place", program, &[]);
    assert!(log.contains("main.mind:3:12"), "{log}");
}

#[test]
fn a_right_value_is_stored() {
    for (name, program, score) in RIGHT {
        assert_both(&format!("kind_right_{name}"), program, &[], *score);
    }
    for (name, program, score) in BUILT {
        assert_build(&format!("kind_right_{name}"), program, &[], *score);
    }
}
