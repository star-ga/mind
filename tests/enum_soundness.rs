// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Enum soundness gate (audit finding 20).
//!
//! A function declared with a BARE SCALAR return that returns a payload-carrying
//! enum constructor on some path was a SILENT MISCOMPILE: the enum value is a
//! heap-record handle (an i64 address), so `divide(5, 0)` returning `Res::Err(0)`
//! leaked a raw pointer as the result. The type-checker has no
//! declared-return-vs-body unification, so it compiled and ran wrong. The
//! `abi_gate` fail-closed gate flags this on the emit path (loud file:line
//! error, no `.so`), and the check refuses it before (E2001). It is inert for any module with no `enum` declaration, so
//! the keystone (0 enums) stays byte-identical.
//!
//! Gate: `cargo test --features "std-surface cross-module-imports"
//!                   --test enum_soundness`

#![cfg(feature = "std-surface")]

use libmind::pipeline::{CompileOptions, compile_source_with_name};

const CODE: &str = "lower::enum_handle_in_scalar_return";

/// The check refuses an enum handle that is returned as a bare scalar: an enum is no number
/// (E2001). The blocker `CODE` stays behind it, for a module that no check has seen.
fn rejects(src: &str) {
    let refused = compile_source_with_name(src, None, &CompileOptions::default());
    let error = format!("{:?}", refused.err().expect(src));
    assert!(error.contains("E2001"), "{error}\nsrc:\n{src}");
}

/// The source must compile with NO enum-handle-return blocker (a legitimate
/// program — fieldless return, enum-typed return, match-to-scalar, ctor-in-arg).
fn accepts(src: &str) {
    let p = compile_source_with_name(src, None, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("should parse + type-check, got {e:?}\nsrc:\n{src}"));
    assert!(
        !p.runnable_blockers.iter().any(|d| d.code == CODE),
        "must NOT be gated, got: {:?}\nsrc:\n{src}",
        p.runnable_blockers
    );
}

#[test]
fn enum_handle_in_scalar_return_is_gated() {
    // The audit case: a payload ctor returned (nested in an if) where i64 is
    // declared — leaked a raw heap pointer; now a loud fail-closed error.
    rejects(
        "enum Res { Ok(i64), Err(i64) }\npub fn divide(a: i64, b: i64) -> i64 { if b == 0 { return Res::Err(0) }\n return a / b }",
    );
    // Tail-position enum ctor on one branch, scalar on the other, declared -> i64.
    rejects(
        "enum Res { Ok(i64), Err(i64) }\npub fn g(x: i64) -> i64 { if x > 0 { Res::Ok(x) } else { x } }",
    );
    // The same in an `else if`, an arm of a `match` and behind a `let`.
    for body in [
        "if x > 0 { x } else if x < 0 { Res::Err(x) } else { 0 }",
        "match x { 0 => x, _ => Res::Ok(x), }",
        "if x > 0 { let y = x; Res::Ok(y) } else { x }",
    ] {
        rejects(&format!(
            "enum Res {{ Ok(i64), Err(i64) }}\npub fn g(x: i64) -> i64 {{ {body} }}"
        ));
    }
    // A last `if` that is a statement of a unit function gives nothing to check.
    accepts(
        "enum Res { Ok(i64), Err(i64) }\nfn f(r: Res) {}\npub fn g(x: i64) { if x > 0 { f(Res::Ok(x)) } else { f(Res::Err(x)) } }",
    );
}

#[test]
fn nested_or_literal_payload_match_fails_closed() {
    // A nested / literal payload sub-pattern (`Some(0)`) bails the desugar to a
    // silent sequential fallback that returns the wrong arm — now a loud
    // fail-closed blocker. (Multi-field bindings like `P(a, b)` DO lower and run
    // — covered by the runtime gate `tests/enum_match_run.rs`, not flagged here.)
    let p = compile_source_with_name(
        "enum Opt { Some(i64), None }\npub fn f(o: Opt) -> i64 { match o { Opt::Some(0) => 1, Opt::Some(v) => v, Opt::None => 0 } }",
        None,
        &CompileOptions::default(),
    )
    .expect("should parse + type-check");
    assert!(
        p.runnable_blockers
            .iter()
            .any(|d| d.code == "lower::enum_match_unsupported_payload"),
        "a nested/literal payload sub-pattern must be gated, got: {:?}",
        p.runnable_blockers
    );
}

#[test]
fn binding_and_wildcard_payloads_not_gated() {
    // The supported shapes — single bind `Some(v)`, wildcard `Some(_)`, and
    // multi-field bindings `P(a, b)` / `P(a, _)` — must NOT be flagged by the
    // nested/literal gate (false-positive guard).
    let p = compile_source_with_name(
        "enum Opt { Some(i64), None }\nenum Pair { P(i64, i64), Q }\npub fn uw(o: Opt, d: i64) -> i64 { match o { Opt::Some(v) => v, Opt::None => d } }\npub fn iss(o: Opt) -> i64 { match o { Opt::Some(_) => 1, Opt::None => 0 } }\npub fn sm(p: Pair) -> i64 { match p { Pair::P(a, b) => a + b, Pair::Q => 0 } }\npub fn fst(p: Pair) -> i64 { match p { Pair::P(a, _) => a, Pair::Q => 0 } }",
        None,
        &CompileOptions::default(),
    )
    .expect("should parse + type-check");
    assert!(
        !p.runnable_blockers
            .iter()
            .any(|d| d.code == "lower::enum_match_unsupported_payload"),
        "binding/wildcard (incl. multi-field) payloads must NOT be gated, got: {:?}",
        p.runnable_blockers
    );
}

#[test]
fn legitimate_enum_programs_still_compile() {
    // Fieldless match -> i64 (bare ordinal tags, not handles).
    accepts(
        "enum Mode { On, Off }\npub fn pick(m: Mode) -> i64 { match m { Mode::On => 1, Mode::Off => 0 } }",
    );
    // Enum-typed return is the CORRECT shape (the must-not-false-positive twin
    // of the rejected case — differs only in `-> Res` vs `-> i64`).
    accepts(
        "enum Res { Ok(i64), Err(i64) }\npub fn divide(a: i64, b: i64) -> Res { if b == 0 { return Res::Err(0) }\n return Res::Ok(a) }",
    );
    // Payload ctor built then MATCHED to a scalar before returning.
    accepts(
        "enum Opt { Some(i64), None }\nfn build(x: i64) -> Opt { Opt::Some(x) }\npub fn probe() -> i64 { let o = build(41)\n match o { Opt::Some(v) => v, Opt::None => 0 } }",
    );
    // Enum ctor in ARGUMENT position (not a return position).
    accepts(
        "enum Mode { On, Off }\nfn use_m(m: Mode) -> i64 { 1 }\npub fn caller() -> i64 { use_m(Mode::On) }",
    );
}

/// The gate alone, for a module that no check has seen: a value that only one path, a list, a
/// field, a payload, a tuple or a branch gives is known by its declaration.
#[test]
fn the_gate_knows_an_enum_value_by_its_declaration() {
    let found = |body: &str| {
        let src = format!(
            "enum R {{ V(i64), N }}\nenum O {{ One(R), No }}\nstruct H {{ last: R }}\ntype Num = i64;\n{body}\n"
        );
        let module = libmind::parser::parse(&src).expect(body);
        let found = libmind::eval::abi_gate::check_enum_handle_scalar_return(&module, &src, None);
        found.iter().filter(|report| report.code == CODE).count()
    };
    for body in [
        "fn f(v: array<R>, n: i64) -> i64 { match n { 0 => 0, _ => v[0], } }",
        "fn f(h: H, n: i64) -> i64 { match n { 0 => 0, _ => h.last, } }",
        "fn f(r: R, n: i64) -> u64 { match n { 0 => 0, _ => r, } }",
        "fn f(r: R, n: i64) -> Num { match n { 0 => 0, _ => r, } }",
        "fn f(o: O) -> i64 { match o { O::One(r) => r, O::No => 0, } }",
        "fn f(o: Option<R>) -> i64 { return match o { Some(r) => r, None => 0, }; }",
        "fn f(n: i64) -> i64 { let (a, b) = (R::V(n), 2); return match b { 0 => 0, _ => a, }; }",
        "fn f(n: i64) -> i64 { let mut q: i64 = 0; if n > 0 { q = R::V(n); } return q; }",
        "fn f(v: array<R>) -> i64 { for r in v { return r; } return 0; }",
    ] {
        assert_eq!(found(body), 1, "{body}");
    }
    for body in [
        "fn f(v: array<R>) -> i64 { match v[0] { R::V(x) => x, R::N => 0, } }",
        "fn f(o: O) -> i64 { match o { O::One(r) => 1, O::No => 0, } }",
        "fn f(n: i64) -> R { let q = R::V(n); return q; }",
        "fn f(n: i64) -> i64 { let mut q: i64 = 0; if n > 0 { let q = R::V(n); } return q; }",
    ] {
        assert_eq!(found(body), 0, "{body}");
    }
}
