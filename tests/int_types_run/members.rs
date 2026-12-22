// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a tuple element, of a constant of another module and of a field, and the number of
//! arguments of a call. A submodule of `int_types_run`.

use crate::common::project_parity::{assert_both, assert_refused};
use crate::widths::both;

/// Before, the build stopped with a panic at `t.1` when `t` had no annotation.
#[test]
fn a_tuple_index_reads_the_type_of_its_element() {
    let pair = "fn f() -> (i64, u64) { return (3, 18446744073709551610); }";
    both(&[
        ("tuple", "", "let t = (3, 4); return t.0 * 10 + t.1;", 34),
        (
            "tuple_call",
            pair,
            "return (f().1 >> 60) as i64 + f().0;",
            18,
        ),
        (
            "tuple_let",
            pair,
            "let t = f(); return (t.1 >> 60) as i64 + t.0;",
            18,
        ),
        (
            "tuple_u8",
            "",
            "let a: u8 = 200; let t = (a, 1); return ((t.0 + t.0) / 3) as i64;",
            48,
        ),
        (
            "tuple_nested",
            "",
            "let t = ((1, 2), 3); return t.0.1 * 10 + t.1;",
            23,
        ),
        (
            "tuple_field",
            "struct P { p: (i64, u32) }",
            "let v: u32 = 4000000000; let q = P { p: (1, v) }; return (q.p.1 / 1000000000) as i64;",
            4,
        ),
        (
            "tuple_payload",
            "",
            "let o: Option<(i64, i64)> = Some((3, 4)); return match o { Some(t) => t.1, None => 0, };",
            4,
        ),
        (
            "tuple_branch_u8",
            "",
            "let k: u8 = 200; let t = if s > 5 { (3, 4) } else { (k, 6) }; return ((t.0 + t.0) / 3) as i64;",
            48,
        ),
        (
            "tuple_branch_u64",
            "",
            "let k: u64 = 18446744073709551610; let t = if s > 5 { (3, 4) } else { (k, 6) }; \
             if t.0 > 5 { return 1; } return 0;",
            1,
        ),
        (
            "option_branch_u8",
            "",
            "let k: u8 = 200; let t = if s > 5 { Some(3) } else { Some(k) }; \
             return ((t.unwrap() + t.unwrap()) / 3) as i64;",
            48,
        ),
        (
            "option_literal",
            "",
            "let k: u8 = 200; let t = Some(200); return (t.unwrap() + k) / 4;",
            100,
        ),
    ]);
    for (name, body, why) in [
        (
            "tuple_number",
            "let t: i64 = 5; return t.1;",
            "without a declared tuple annotation",
        ),
        (
            "tuple_past",
            "let t: (i64, i64) = (1, 2); return t.7;",
            "out of bounds",
        ),
        (
            "tuple_float",
            "let t = (1.5, 2); return t.1;",
            "a float element",
        ),
    ] {
        let main = format!("fn score() -> i64 {{ {body} }}");
        assert_refused(&format!("width_{name}"), &main, &[], &["E6009", why]);
    }
}

/// `lib_a.K` is the constant of `lib_a`. Before, the build read the `K` of the reading module.
#[test]
fn a_qualified_constant_is_that_of_its_module() {
    let k = "pub const K: u8 = 200;";
    let wide = "pub const K: u64 = 0 - 1;\npub const L: u64 = K / 2;";
    for (name, main, lib_a, want) in [
        (
            "constant",
            "const K: i64 = 1000;\nfn score() -> i64 { return K / 100 + ((lib_a.K + lib_a.K) / 3) as i64; }",
            k,
            58,
        ),
        (
            "local",
            "fn score() -> i64 { let K: i64 = 7; return lib_a.K as i64 + K; }",
            k,
            207,
        ),
        (
            "parameter",
            "fn g(K: i64) -> i64 { return lib_a.K as i64 + K; }\nfn score() -> i64 { return g(7); }",
            k,
            207,
        ),
        (
            "loop",
            "fn score() -> i64 { let mut n: i64 = 0; for K in 0..3 { n = n + lib_a.K as i64; } return n - 500; }",
            k,
            100,
        ),
        (
            "expression",
            "const K: i64 = 2;\nfn score() -> i64 { if lib_a.L == 9223372036854775807 { return K; } return 0; }",
            wide,
            2,
        ),
        (
            "bare_expression",
            "fn score() -> i64 { if L == 9223372036854775807 { return 1; } return 0; }",
            wide,
            1,
        ),
    ] {
        let main = format!("import lib_a;\n{main}");
        assert_both(
            &format!("qualified_{name}"),
            &main,
            &[("lib_a", lib_a)],
            want,
        );
    }
    let main = "import lib_a;\nconst K: i64 = 9;\nfn score() -> i64 { return lib_a.K; }";
    let other = [("lib_a", "pub const M: i64 = 1;")];
    let why = ["E6009", "name that its module does not export"];
    assert_refused("qualified_absent", main, &other, &why);
}
