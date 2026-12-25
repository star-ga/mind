// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record through a generic function that only moves it: the result is that record, so a
//! field and a method of it read the right cells. A generic function that does more with its
//! argument than to move it stays refused at a record.
//!
//! `mindc test` runs no trait, so the method of a trait stands in the build alone.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build, assert_refused};

const DECLS: &str = "struct S { a: i64 }
struct B { a: i64 }
fn same<X>(x: X) -> X { x }
fn wrap<X>(x: X) -> Option<X> { Some(x) }
fn pair<X>(x: X) -> [X; 2] { return [x, x]; }
fn mk() -> S { S { a: 4 } }
fn take(s: S) -> i64 { s.a }
";

const PLAIN: &str = "fn s_big(self: S) -> i64 { self.a * 2 }
fn b_big(self: B) -> i64 { self.a * 3 }
";

const TRAIT: &str = "trait T { fn big(self) -> i64; }
impl T for S { fn big(self) -> i64 { self.a * 2 } }
impl T for B { fn big(self) -> i64 { self.a * 3 } }
";

fn program(methods: &str, body: &str) -> String {
    format!("{DECLS}{methods}fn score() -> i64 {{\n    let s = S {{ a: 4 }};\n{body}\n}}\n")
}

#[test]
fn a_field_of_the_result_is_the_field_of_the_record() {
    for (stem, body, want) in [
        ("let", "let q = same(s); return q.a * 2;", 8),
        ("direct", "return same(s).a * 2;", 8),
        ("literal", "return same(S { a: 7 }).a;", 7),
        ("call", "return same(mk()).a;", 4),
        ("nested", "let q = same(same(s)); return q.a;", 4),
        ("two", "return same(s).a + same(4);", 8),
        (
            "option",
            "return match wrap(s) { Some(v) => take(v), None => 0, };",
            4,
        ),
        ("array", "let p = pair(s); return p[0].a + p[1].a;", 8),
    ] {
        assert_both(
            &format!("generic_record_{stem}"),
            &program("", body),
            &[],
            want,
        );
    }
}

#[test]
fn a_method_of_the_result_is_the_method_of_its_record() {
    let body =
        "let q = same(s); let r = same(B { a: 4 }); return q.big() + r.big() + same(s).big();";
    assert_both("generic_record_method", &program(PLAIN, body), &[], 28);
    assert_build("generic_record_trait", &program(TRAIT, body), &[], 28);
}

#[test]
fn a_generic_function_that_works_with_its_argument_refuses_a_record() {
    for (stem, function, code) in [
        ("sum", "fn f<X>(x: X) -> X { x + x }", "E2005"),
        ("number", "fn f<X>(x: X) -> i64 { x }", "unresolved_generic"),
    ] {
        let main = program(function, "let q = f(s); return 0;");
        let name = format!("generic_record_refused_{stem}");
        assert_refused(&name, &main, &[], &[code]);
    }
    let main = program("", "if same(s) == same(s) { return 1; } return 0;");
    assert_refused("generic_record_equal", &main, &[], &["`==`"]);
    let main = program("", "print(same(s)); return 0;");
    assert_refused("generic_record_print", &main, &[], &["print_operand"]);
}

/// A value of a type parameter in a field: numbers go into an `i64` field, and a text that the
/// instance brings there is still refused.
#[test]
fn a_value_of_a_type_parameter_in_a_field() {
    let main = "struct P { x: i64 }
fn f<T>(t: T) -> i64 { let q = P { x: t }; return q.x; }
fn score() -> i64 { return f(5) + f(3); }
";
    assert_both("generic_value_in_field", main, &[], 8);
    let text = main.replace("f(5) + f(3)", "f(\"ab\")");
    assert_refused("generic_text_in_field", &text, &[], &["unresolved_generic"]);
}

const TWO: &str = "struct H { k: i64 }
fn keep<X, N>(x: X, n: N) -> X { x }
fn pick<X, N>(x: X, y: X, n: N) -> X { if n > 2 { x } else { y } }
fn next<X, N>(x: X, n: N) -> N { n + 1 }
fn h_pass<X>(h: H, x: X) -> X { return x; }
fn h_num<X>(h: H, x: X) -> i64 { x }
fn s_big(self: S) -> i64 { self.a * 2 }
";

/// Several type parameters, one of them at a record. Mutants: only a scalar binds a type
/// parameter, or the result of the call keeps the name `X`.
#[test]
fn a_record_beside_another_type_parameter() {
    for (stem, body, want) in [
        ("keep", "let q = keep(s, 2.5); return q.a * 2;", 8),
        ("method", "let q = keep(s, 7); return q.big();", 8),
        (
            "pick",
            "let t = S { a: 9 }; let n: u8 = 200;
    let q = pick(t, s, n); return q.a * 10 + pick(t, s, 1).a;",
            94,
        ),
        (
            "nested",
            "let q = same(keep(pick(s, mk(), 3), true)); return q.big() + q.a;",
            12,
        ),
        (
            "receiver",
            "let h = H { k: 1 }; let q = h.pass(s); return q.a + h.pass(3) + h.pass(s).big();",
            15,
        ),
    ] {
        let name = format!("generic_record_two_{stem}");
        assert_both(&name, &program(TWO, body), &[], want);
    }
}

/// Each call that has no instance is refused before the link, in a method and in the body of
/// another generic function too, and so is a type parameter that no argument gives.
/// A type parameter that stands only in the body needs no type from the arguments.
#[test]
fn a_type_parameter_that_stands_only_in_the_body_needs_no_type() {
    for (stem, function, want) in [
        ("body", "fn f<X, N>(x: i64) -> i64 { let y: N = 1; 2 }", 2),
        (
            "bound_one",
            "fn f<X, N>(x: X) -> i64 { let y: N = 1; 5 }",
            5,
        ),
        (
            "held",
            "fn f<X, N>(x: i64) -> i64 { let y: N = 4; let z: N = y; x + z }",
            7,
        ),
        (
            "cast",
            "fn f<N>(x: i64) -> i64 { let y: N = x as N; y + 2 }",
            5,
        ),
        (
            "inner_call",
            "fn keep_it<T>(v: T) -> T { v }
fn f<X, N>(x: i64) -> i64 { let y: N = 2.5; let z: f64 = keep_it(y); (z * 2.0) as i64 }",
            5,
        ),
    ] {
        let name = format!("generic_body_only_{stem}");
        assert_both(&name, &program(function, "return f(3);"), &[], want);
    }
}

#[test]
fn a_record_that_is_not_only_moved_is_refused_wherever_the_call_stands() {
    let own = "unresolved_generic";
    let inner = "call of a generic function at these types";
    for (stem, function, body, needle) in [
        (
            "value",
            "fn f<X, N>(x: X, n: N) -> i64 { x }",
            "return f(s, 1);",
            own,
        ),
        (
            "head",
            "fn f<X, N>(x: X, n: N) -> X { if n > 2 { x } else { x } }",
            "let q = f(3, s); return q;",
            "E2005",
        ),
        ("unread", TWO, "return next(s, 1);", own),
        (
            "types",
            "fn f<X>(x: X, y: X) -> X { x }",
            "let q = f(s, B { a: 1 }); return q.a;",
            own,
        ),
        (
            "receiver",
            TWO,
            "let h = H { k: 1 }; return h.num(s);",
            inner,
        ),
        (
            "inner",
            "fn f<X>(x: X) -> i64 { x }
fn g<N>(n: N) -> i64 { let r = S { a: 1 }; return f(r); }",
            "return g(3);",
            inner,
        ),
    ] {
        let name = format!("generic_record_two_refused_{stem}");
        assert_refused(&name, &program(function, body), &[], &[needle]);
    }
}

/// A `u64` literal in a local of a type parameter keeps its order at a `u64` instance. Mutant:
/// `instantiate` rewrites the signature only, so the body keeps the name `N` and no build links.
#[test]
fn a_u64_literal_in_a_local_of_a_type_parameter() {
    let main = "fn f<N>(x: N) -> i64 {
    let y: N = 18000000000000000000u64
    if y > x { return 1 }
    return 0
}
fn g<N>(x: N, z: N) -> i64 {
    let y: N = 18000000000000000000u64
    if y > x { return 1 }
    return 0
}
fn score() -> i64 {
    let a: u64 = 5
    return f(a) + f(5u64) * 2 + g(a, 6) * 4
}
";
    assert_both("generic_u64_literal_local", main, &[], 7);
}
