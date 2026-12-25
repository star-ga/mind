// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The `region { }` escape fence (`safety::region_escape`, RFC 0010 §3.2).
//!
//! A region frees every allocation it tracks at its exit. A value that still
//! points at such an allocation after the exit is a dangling pointer. The
//! checker must refuse each route by which a tracked record, handle or raw
//! pointer leaves the region, wherever the region sits in the program. The
//! accept cases keep the scalar results that read data out before the exit.

#![cfg(feature = "std-surface")]

use libmind::parser::parse;
use libmind::type_checker::{TypeEnv, check_module_types};

const STRUCTS: &str = "struct P { a: i64, b: i64 }\nstruct W { inner: P, n: i64 }\n\
                       enum Opt { Some(i64), None }\n";

/// The `safety::region_escape` diagnostics of `body` (prefixed with STRUCTS).
fn escapes(body: &str) -> usize {
    let src = format!("{STRUCTS}{body}");
    let module = parse(&src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    check_module_types(&module, &src, &TypeEnv::default())
        .iter()
        .filter(|d| format!("{d:?}").contains("region_escape"))
        .count()
}

fn refused(body: &str) {
    assert!(
        escapes(body) > 0,
        "the region escape was not refused:\n{body}"
    );
}

fn accepted(body: &str) {
    assert_eq!(
        escapes(body),
        0,
        "a scalar region result was refused:\n{body}"
    );
}

#[test]
fn a_record_bound_in_the_region_is_refused_as_its_result() {
    refused(
        "fn main() -> i64 {\n    let p: P = region { let q = P { a: 7, b: 0 }; q }\n    \
         let z: i64 = __mind_alloc(8)\n    __mind_store_i64(z, 66)\n    return p.a\n}\n",
    );
}

#[test]
fn a_record_literal_is_refused_as_the_result() {
    refused("fn f() -> i64 {\n    let p: P = region { P { a: 7, b: 0 } }\n    return p.a\n}\n");
}

#[test]
fn an_alias_of_a_tracked_record_is_refused() {
    refused(
        "fn f() -> i64 {\n    let p: P = region { let q = P { a: 7, b: 0 }; let r = q; r }\n    return p.a\n}\n",
    );
}

#[test]
fn a_tuple_and_an_enum_payload_are_refused() {
    refused("fn f() -> i64 {\n    let t = region { (1, 2) }\n    return 0\n}\n");
    refused("fn f() -> i64 {\n    let o = region { Opt::Some(5) }\n    return 0\n}\n");
}

#[test]
fn a_record_field_of_record_type_is_refused() {
    refused(
        "fn f() -> i64 {\n    let p: P = region { let w = W { inner: P { a: 1, b: 2 }, n: 3 }; w.inner }\n    \
         return p.a\n}\n",
    );
}

#[test]
fn a_tracked_pointer_through_an_if_result_is_refused() {
    refused(
        "fn f(c: bool) -> i64 {\n    let p: P = region { let q = P { a: 7, b: 0 }; if c { q } else { q } }\n    \
         return p.a\n}\n",
    );
}

#[test]
fn a_region_inside_if_while_return_and_a_call_is_checked() {
    refused(
        "fn f(c: bool) -> i64 {\n    if c {\n        let p = region { let z = __mind_alloc(8); z }\n        \
         return p\n    }\n    return 0\n}\n",
    );
    refused(
        "fn f(c: bool) -> i64 {\n    let mut s = 0\n    while c {\n        \
         s = region { let z = __mind_alloc(8); z }\n    }\n    return s\n}\n",
    );
    refused("fn f() -> i64 {\n    return region { __mind_alloc(8) }\n}\n");
    refused(
        "fn g(x: i64) -> i64 {\n    return x\n}\nfn f() -> i64 {\n    return g(region { __mind_alloc(8) })\n}\n",
    );
}

#[test]
fn a_tracked_pointer_assigned_to_an_outer_name_is_refused() {
    refused(
        "fn f() -> i64 {\n    let mut out = 0\n    let r = region { let z = __mind_alloc(8); out = z; 0 }\n    \
         return out + r\n}\n",
    );
}

#[test]
fn a_tracked_pointer_carried_around_a_loop_is_refused() {
    refused(
        "fn f(c: bool) -> i64 {\n    let p = region {\n        let z = __mind_alloc(8)\n        \
         let mut s = 0\n        let mut r = 0\n        while c {\n            s = r\n            r = z\n        }\n        \
         s\n    }\n    return p\n}\n",
    );
}

#[test]
fn scalar_results_read_out_before_the_exit_are_accepted() {
    accepted("fn f() -> i64 {\n    return region { let p = P { a: 3, b: 4 }; p.a + p.b }\n}\n");
    accepted(
        "fn f() -> i64 {\n    return region { let z = __mind_alloc(8); __mind_store_i64(z, 7); \
         __mind_load_i64(z) }\n}\n",
    );
    accepted(
        "fn f(c: bool) -> i64 {\n    if c {\n        return region { let w = W { inner: P { a: 1, b: 2 }, n: 3 }; \
         w.n }\n    }\n    return 0\n}\n",
    );
    accepted(
        "fn f() -> i64 {\n    let mut x = 0\n    x = region { let y = 42; y }\n    return x\n}\n",
    );
}

/// End to end: `mindc check` refuses the record escape with a non-zero status.
#[test]
fn mindc_check_refuses_the_record_escape() {
    let dir = tempfile::tempdir().expect("scratch dir");
    let src = dir.path().join("uaf.mind");
    let body = "struct P { a: i64 }\nfn main() -> i64 {\n    let p: P = region { let q = P { a: 7 }; q }\n    \
                let z: i64 = __mind_alloc(8)\n    __mind_store_i64(z, 66)\n    return p.a\n}\n";
    std::fs::write(&src, body).expect("write source");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["check", src.to_str().expect("utf-8 path"), "--no-fmt"])
        .output()
        .expect("run mindc");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success(),
        "mindc check accepted the escape:\n{text}"
    );
    assert!(
        text.contains("region_escape"),
        "no region_escape diagnostic:\n{text}"
    );
}

#[test]
fn a_let_in_a_while_body_does_not_hide_an_outer_name() {
    refused(
        "fn f(c: bool) -> i64 {\n    let mut t = 0\n    let r = region { let z = __mind_alloc(8)\n    \
         while c { let t = 1 }\n    t = z\n    0 }\n    return __mind_load_i64(t) + r\n}\n",
    );
}

#[test]
fn a_method_call_that_returns_a_region_record_is_refused() {
    let me = "fn me(p: P) -> P {\n    return p\n}\nfn p_mk(p: P) -> P {\n    return p\n}\n";
    refused(&format!(
        "{me}fn f() -> i64 {{\n    let p: P = region {{ let q = P {{ a: 1, b: 2 }}; q.me() }}\n    return p.a\n}}\n"
    ));
    refused(&format!(
        "{me}fn f() -> i64 {{\n    let p: P = region {{ let q = P {{ a: 1, b: 2 }}; P.mk(q) }}\n    return p.a\n}}\n"
    ));
    accepted(
        "fn p_sum(p: P) -> i64 {\n    return p.a + p.b\n}\nfn f() -> i64 {\n    \
         return region { let q = P { a: 1, b: 2 }; q.sum() }\n}\n",
    );
}

#[test]
fn a_reused_name_is_judged_by_its_own_binding() {
    accepted(
        "fn f(c: bool) -> i64 {\n    return region { if c { let q = P { a: 1, b: 2 } }\n    let q = 5\n    q }\n}\n",
    );
    accepted(
        "fn f(c: bool) -> i64 {\n    let q = 5\n    return region { if c { let q = P { a: 1, b: 2 } }\n    q }\n}\n",
    );
    refused(
        "fn f(c: bool) -> i64 {\n    let p: P = region { if c { let q = 5 }\n    let q = P { a: 1, b: 2 }\n    q }\n    \
         return p.a\n}\n",
    );
    refused(
        "fn f(k: i64) -> i64 {\n    let p: P = region { match k { 0 => { let q = P { a: 1, b: 2 }; q }, \
         _ => { P { a: 3, b: 4 } } } }\n    return p.a\n}\n",
    );
    refused(
        "fn f(c: bool) -> i64 {\n    let p: P = region { if c { let r = P { a: 1, b: 2 }; r } else { P { a: 3, b: 4 } } }\n    \
         return p.a\n}\n",
    );
}

#[test]
fn a_store_through_a_local_alias_of_outer_memory_is_refused() {
    refused(
        "fn f(o: W) -> i64 {\n    let r = region { let a = o; a.inner = P { a: 1, b: 2 }; 0 }\n    \
         return o.inner.a + r\n}\n",
    );
    refused(
        "fn f(o: W) -> i64 {\n    let r = region { let w = W { inner: o.inner, n: 0 }; w.inner.a = 1; \
         let z = __mind_alloc(8); w.inner.b = z; 0 }\n    return o.inner.b + r\n}\n",
    );
}

#[test]
fn a_region_container_that_holds_a_pointer_may_not_leave() {
    refused(
        "fn f() -> i64 {\n    let xs = region { let z = __mind_alloc(8); let mut ys = [0, 0]; ys[0] = z; ys }\n    \
         return xs[0]\n}\n",
    );
    accepted(
        "fn f() -> i64 {\n    return region { let w = W { inner: P { a: 1, b: 2 }, n: 3 }; \
         w.inner = P { a: 5, b: 6 }; w.n }\n}\n",
    );
}

#[test]
fn a_tuple_element_and_a_double_complement_are_followed() {
    refused(
        "fn f() -> i64 {\n    let p: P = region { let t = (P { a: 1, b: 2 }, 3); t.0 }\n    return p.a\n}\n",
    );
    refused(
        "fn f() -> i64 {\n    let h = region { let z = __mind_alloc(8); ~~z }\n    return __mind_load_i64(h)\n}\n",
    );
}
