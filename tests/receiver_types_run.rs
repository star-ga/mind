// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a method or field receiver, on the compiled build and `mindc test`.
//!
//! Lowering looks up the declared return of a callee in one table per module, with the owner
//! that the import resolver selects. Before, the body of an `if`, a loop or a match arm read a
//! program-wide table keyed by the bare name: a function of a module that the caller did not
//! import decided the layout of a field read (a silent wrong value) or the method of a call (a
//! crash). A receiver whose type no declaration gives is the refusal E6009, never a panic.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test receiver_types_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused};

const REFUSAL: &[&str] = &["E6009", "could not be resolved", "receiver is unknown"];

const MAIN_OF_TWO: &str = "import lib_a;\nimport lib_b;\n\
    fn score() -> i64 { return lib_a.go(1) + lib_b.other(0); }";
/// `lib_a` declares its own `v` that returns this struct.
const V_STRUCT: &str = "struct A { x: i64, y: i64, len: i64 }\n\
    fn v(x: i64) -> A { return A { x: 10, y: 20, len: 30 }; }\n";
/// `lib_b` exports a `v` of another type.
const V_STRING: &str = "pub fn v(x: i64) -> string { return \"ab\"; }\n\
    pub fn other(x: i64) -> i64 { return x; }";
const V_RESULT: &str = "pub fn v(x: i64) -> Result<i64, i64> { return Ok(x); }\n\
    pub fn other(x: i64) -> i64 { return x; }";
const V_ARRAY: &str = "pub fn v(x: i64) -> array<i64> { return [5, 6]; }\n\
    pub fn other(x: i64) -> i64 { return x; }";

#[test]
fn a_field_of_a_call_reads_the_callee_of_its_own_module_in_every_body() {
    let bodies = [
        ("arm", "return match z { 1 => v(1).len, _ => 0, };"),
        ("if", "if z > 0 { return v(1).len; } return 0;"),
        ("cond", "if v(1).len == 30 { return 30; } return 0;"),
        (
            "while",
            "let mut s: i64 = 0; while s < 30 { s = s + v(2).len; } return s;",
        ),
        (
            "for",
            "let mut s: i64 = 0; for i in 0..1 { s = s + v(i).len; } return s;",
        ),
        (
            "block",
            "let s: i64 = { let q: i64 = 0; v(q).len }; return s;",
        ),
        (
            "let",
            "let mut s: i64 = 0; if z > 0 { let q = v(1); s = q.len; } return s;",
        ),
    ];
    for (name, body) in bodies {
        let lib_a = format!("{V_STRUCT}pub fn go(z: i64) -> i64 {{ {body} }}");
        let lib_b = if name == "let" { V_ARRAY } else { V_STRING };
        let modules = [("lib_a", lib_a.as_str()), ("lib_b", lib_b)];
        assert_both(&format!("field_{name}"), MAIN_OF_TWO, &modules, 30);
        let one_file = format!("{V_STRUCT}fn score() -> i64 {{ let z: i64 = 1; {body} }}");
        assert_both(&format!("field_{name}_one_file"), &one_file, &[], 30);
    }
}

/// The receiver is an `i64`: no import may lend it the `Result` of another module.
#[test]
fn a_method_never_takes_the_return_type_of_an_unrelated_module() {
    for (name, body) in [
        ("top", "return v(3).is_ok() as i64;"),
        ("if", "if z > 0 { return v(3).is_ok() as i64; } return 0;"),
        ("cond", "if v(3).is_ok() { return 1; } return 0;"),
        ("arm", "return match z { 1 => v(3).unwrap(), _ => 0, };"),
    ] {
        let lib_a =
            format!("fn v(x: i64) -> i64 {{ return x; }}\npub fn go(z: i64) -> i64 {{ {body} }}");
        let modules = [("lib_a", lib_a.as_str()), ("lib_b", V_RESULT)];
        assert_refused(&format!("method_{name}"), MAIN_OF_TWO, &modules, REFUSAL);
    }
}

#[test]
fn an_imported_callee_types_its_receiver_in_a_nested_body() {
    let lib_a = "struct A { x: i64, y: i64, len: i64 }\n\
        pub fn v(x: i64) -> Result<i64, i64> { return Ok(x); }\n\
        pub fn w(x: i64) -> A { return A { x: 1, y: 2, len: 8 }; }";
    let main = "import lib_a;\nfn score() -> i64 {\n    let z: i64 = 1;\n    let mut s: i64 = 0;\n    \
        if lib_a.v(3).is_ok() { s = 1; }\n    return s + match z { 1 => lib_a.w(1).len, _ => 0, };\n}";
    assert_both("imported_nested", main, &[("lib_a", lib_a)], 9);
}

/// The narrow and `f64` returns of a callee hold in a nested body too: `(gu8() + 11) / 2`
/// wrapped at the top level of a function and gave 133 inside an `if`.
#[test]
fn a_narrow_return_wraps_in_a_nested_body() {
    let main = "fn gu8() -> u8 { return 255; }\nfn score() -> i64 {\n    let z: i64 = 1;\n    \
        let mut s: i64 = 0;\n    if z > 0 { s = ((gu8() + 11) / 2) as i64; }\n    return s;\n}";
    assert_both("narrow_nested", main, &[], 5);
}

const OPT: &str = "fn mk(x: i64) -> Option<i64> { if x > 0 { return Some(x); } return None; }\n\
    struct H { r: Option<i64>, n: i64 }\ntype R = Result<i64, i64>\n\
    fn rk(x: i64) -> R { if x > 0 { return Ok(x); } return Err(9); }\n";

#[test]
fn every_receiver_with_a_known_sum_type_works_in_the_build() {
    let cases: &[(&str, &str, i64)] = &[
        (
            "let_call",
            "let r = mk(4); if r.is_some() { return r.unwrap(); } return 0;",
            4,
        ),
        ("let_ctor", "let r = Some(4); return r.unwrap();", 4),
        (
            "let_none",
            "let mut r = None; r = mk(5); return r.unwrap();",
            5,
        ),
        (
            "field",
            "let h = H { r: Some(4), n: 1 }; return h.r.unwrap() + h.r.is_none();",
            4,
        ),
        (
            "field_nested",
            "let h = H { r: None, n: 1 }; if h.n > 0 { return h.r.unwrap_or(6); } return 0;",
            6,
        ),
        (
            "alias_let",
            "let r: R = rk(0); if r.is_err() { return 1; } return 0;",
            1,
        ),
        ("alias_call", "return rk(7).unwrap();", 7),
        ("paren", "return (mk(4)).unwrap();", 4),
        (
            "if_value",
            "let z: i64 = 1; let r = if z > 0 { mk(4) } else { None }; return r.unwrap();",
            4,
        ),
        (
            "match_value",
            "let z: i64 = 1; let r = match z { 0 => None, _ => Some(4), }; return r.unwrap();",
            4,
        ),
        (
            "shadow",
            "let r = Some(4); let mut s: i64 = 0; if r.is_some() { let r: i64 = 2; s = r; } return s + r.unwrap();",
            6,
        ),
        (
            "nested_let",
            "let mut s: i64 = 0; while s < 4 { let r = mk(4); s = r.unwrap(); } return s;",
            4,
        ),
    ];
    for (name, body, want) in cases {
        let main = format!("{OPT}fn score() -> i64 {{ {body} }}");
        assert_both(&format!("sum_{name}"), &main, &[], *want);
    }
    let param = "type R = Result<i64, i64>\nfn g(r: R) -> i64 { return r.unwrap(); }\n\
        fn b(r: &Option<i64>) -> i64 { return r.unwrap(); }\n\
        fn score() -> i64 { let o = Some(3); return g(Ok(4)) + b(&o); }";
    assert_both("sum_param", param, &[], 7);
    let chain = "fn mk(x: i64) -> Option<Option<i64>> { return Some(Some(x)); }\n\
        fn score() -> i64 { let r = mk(3); return mk(4).unwrap().unwrap() + r.unwrap().unwrap(); }";
    assert_both("sum_chain", chain, &[], 7);
    // `mindc test` has no `h.find(..)` form yet, so the build stands alone here.
    let method = "struct H { n: i64 }\nfn h_find(h: H, k: i64) -> Option<i64> { return Some(h.n + k); }\n\
        fn score() -> i64 { let h = H { n: 4 }; let z: i64 = 1; if z > 0 { return h.find(1).unwrap(); } return 0; }";
    assert_build("sum_method", method, &[], 5);
}

#[test]
fn a_receiver_with_no_known_type_is_a_typed_refusal() {
    let cases = [
        (
            "element",
            "let xs: array<Option<i64>> = [Some(4), None]; return xs[0].unwrap();",
        ),
        (
            "payload",
            "let q = Some(Some(4)); return match q { Some(p) => p.unwrap(), None => 0, };",
        ),
        ("integer", "let r = 4; return r.unwrap();"),
        (
            "shadowed",
            "let r = Some(4); if r.is_some() { let r = 5; return r.unwrap(); } return 0;",
        ),
        ("payload_of_integer", "return mk(4).unwrap().unwrap();"),
        ("other_method", "let r = 4; return r.frob(1);"),
        ("other_method_no_argument", "let r = 4; return r.frob();"),
    ];
    for (name, body) in cases {
        let main = format!("{OPT}fn score() -> i64 {{ {body} }}");
        assert_refused(&format!("unknown_{name}"), &main, &[], REFUSAL);
    }
}

/// Two modules declare a struct `A` with other field orders: a call result has the layout of the
/// module that declares the function, whether or not the caller imports the other module.
#[test]
fn a_returned_struct_has_the_layout_of_its_owner() {
    let one = "pub struct A { x: i64, y: i64 }\npub fn mk() -> A { return A { x: 1, y: 5 }; }\n\
        pub struct O { k: i64, inner: A }\npub fn out() -> O { return O { k: 1, inner: mk() }; }\n\
        pub fn many() -> [A; 2] { return [A { x: 1, y: 4 }, A { x: 2, y: 5 }]; }";
    let two = "pub struct A { y: i64, x: i64 }\npub fn mk2() -> A { return A { y: 7, x: 9 }; }";
    let modules = [("lib_a", one), ("lib_b", two)];
    for (name, body, want) in [
        ("let", "let p = lib_a.mk(); return p.y;", 5),
        ("both", "return lib_a.mk().y + lib_b.mk2().y;", 12),
        ("chained", "let p = lib_a.out(); return p.inner.y;", 5),
        ("element", "return lib_a.many()[1].y;", 5),
    ] {
        let main = format!("import lib_a;\nimport lib_b;\nfn score() -> i64 {{ {body} }}");
        assert_both(&format!("owner_{name}"), &main, &modules, want);
    }
    let main = "import lib_a;\nfn score() -> i64 { let p = lib_a.mk(); return p.y; }";
    assert_both("owner_unrelated", main, &modules, 5);
}

/// `0 - 1` of `u64` is the largest value on both engines; a signed value stays signed.
#[test]
fn a_u64_value_is_unsigned_on_both_engines() {
    let pre = "fn f(a: u64, b: u64) -> u64 { return a - b; }\nfn h(big: i64) -> i64 { if big > 5 { return 1; } return 0; }\n";
    for (name, body, want) in [
        ("local", "if big > 5 { return 1; } return 0;", 1),
        ("expr", "if zero - one > 5 { return 1; } return 0;", 1),
        ("call", "if f(0, 1) > 5 { return 1; } return 0;", 1),
        (
            "inferred",
            "let m = f(0, 1) / 2; if m * 2 > 5 { return 1; } return 0;",
            1,
        ),
        ("shift", "return (big >> 60) as i64;", 15),
        (
            "reassigned",
            "let mut m: u64 = 1; m = m - 2; if m > 5 { return 1; } return 0;",
            1,
        ),
        (
            "signed",
            "let n: i64 = 0 - 1; if n > 5 { return 1; } return h(n);",
            0,
        ),
        (
            "shadow",
            "if one > 0 { let big: i64 = 0 - 1; if big > 5 { return 1; } } return 0;",
            0,
        ),
        (
            "length",
            "let xs: array<i64> = [1, 2, 3]; return xs.length();",
            3,
        ),
    ] {
        let lets = "let one: u64 = 1; let zero: u64 = 0; let big: u64 = zero - one;";
        let main = format!("{pre}fn score() -> i64 {{ {lets} {body} }}");
        assert_both(&format!("u64_{name}"), &main, &[], want);
    }
}
