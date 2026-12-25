// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Match scrutinee EVALUATED-ONCE runtime gate (audit #7).
//!
//! The `match`-desugar embeds the scrutinee node into EVERY arm's discriminant
//! test and each payload bind (~6 clone sites in `desugar_match_to_if`), so
//! before the fix a `match f() { 0 => …, 1 => …, _ => … }` re-lowered and
//! re-evaluated `f()` up to once PER ARM TESTED at runtime — duplicating any
//! side effects — whereas the interpreter oracle evaluates the scrutinee
//! EXACTLY once. The fix gates on `must_hold(scrutinee, guards)`: an effectful
//! scrutinee is pre-bound ONCE into a span-unique hidden `let __match_scrut_*`
//! and that ident is embedded everywhere; a pure scrutinee keeps the
//! byte-identical embed-verbatim path.
//!
//! Call-count is made OBSERVABLE deterministically via a shared-mutable heap
//! counter (`bytes[8].zero()` + `__mind_{load,store}_i64`): `tick` bumps the
//! counter and returns the tag, so the counter advances once per REAL
//! evaluation. Each function is compiled to a `.so`, dlopen-called, and its
//! return (result * scale + observed call-count) is asserted against the hand
//! oracle. Covers: a plain call scrutinee (gate ON), a payload-carrying enum
//! scrutinee (gate ON, more embed sites), a NESTED gated match in an arm body
//! (audit caveat F — distinct span-unique temps must not collide), and a pure
//! ident scrutinee (gate OFF — the byte-neutral common path).
//!
//! Gate: `cargo test --features "std-surface mlir-build" --test match_scrutinee_once`

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;
use common::mindc_bin;

use std::process::Command;

const SRC: &str = r#"
enum E { A(i64), B(i64) }

// Effectful scrutinee helper: bump the shared counter at `ctr`, return `tag`.
fn tick(ctr: i64, tag: i64) -> i64 {
    let cur = __mind_load_i64(ctr)
    let _ = __mind_store_i64(ctr, cur + 1)
    return tag
}

// Effectful enum-producing scrutinee: bump the counter, return E.A/E.B(payload).
fn tick_e(ctr: i64, tag: i64, payload: i64) -> E {
    let cur = __mind_load_i64(ctr)
    let _ = __mind_store_i64(ctr, cur + 1)
    if tag == 0 { return E.A(payload) }
    return E.B(payload)
}

// GATE ON: int-literal arms over a call scrutinee. tag 1 => 200, called ONCE.
// fix => 200*10 + 1 = 2001 ; per-arm bug (tests arm0 then arm1) => 2002.
pub fn scrut_once() -> i64 {
    let ctr = bytes[8].zero()
    let r = match tick(ctr, 1) {
        0 => 100,
        1 => 200,
        _ => 300,
    }
    return r * 10 + __mind_load_i64(ctr)
}

// GATE ON: payload-carrying enum scrutinee — the desugar embeds the scrutinee
// at MORE sites (tag load + payload field bind), so per-arm re-eval would
// advance the counter further. E.B(42) => 42+2 = 44, called ONCE.
// fix => 44*10 + 1 = 441.
pub fn scrut_once_payload() -> i64 {
    let ctr = bytes[8].zero()
    let r = match tick_e(ctr, 1, 42) {
        E.A(v) => v + 1,
        E.B(v) => v + 2,
        _ => 0,
    }
    return r * 10 + __mind_load_i64(ctr)
}

// NESTED gated match inside an arm body (audit caveat F): each match binds its
// OWN span-unique __match_scrut_*, so the inner pre-bind cannot collide with the
// outer one. Both scrutinees must evaluate exactly once.
// outer tag 1 -> inner tag 2 -> 77 ; outer called ONCE, inner called ONCE.
// fix => 77*10000 + 1*100 + 1 = 770101.
pub fn nested_scrut() -> i64 {
    let outer = bytes[8].zero()
    let inner = bytes[8].zero()
    let r = match tick(outer, 1) {
        0 => 10,
        1 => {
            let s = match tick(inner, 2) {
                2 => 77,
                _ => 88,
            }
            s
        }
        _ => 99,
    }
    return r * 10000 + __mind_load_i64(outer) * 100 + __mind_load_i64(inner)
}

// GATE OFF: pure (ident) scrutinee — the byte-neutral common path. Must still
// select the correct arm. tag 1 => 200.
pub fn scrut_pure() -> i64 {
    let tag = 1
    let r = match tag {
        0 => 100,
        1 => 200,
        _ => 300,
    }
    return r
}
"#;

// A payload may take the name of the value that is matched. The value is evaluated once,
// before the payload has its name: a later slot and the test after a false guard read it.
const SRC_NAMES: &str = r#"
enum T { P(i64, i64), N }
enum W { One(T), Z }
enum V { Two { x: i64, y: i64 }, E }

pub fn guard_falls() -> i64 {
    let q: Option<i64> = Some(4)
    let r: i64 = match q { Some(q) if q > 100 => 9, Some(w) => w * 10, None => 0, }
    return r
}

fn two(t: T) -> i64 { match t { T::P(t, u) => t * 100 + u, T::N => 0 } }
pub fn two_slots() -> i64 { two(T::P(2, 3)) }

fn looped(t: T) -> i64 {
    let mut s: i64 = 0
    let mut i: i64 = 0
    while i < 3 {
        match t { T::P(t, u) => { s = s + t + u; }, T::N => { s = s + 100; } }
        i = i + 1
    }
    s
}
pub fn in_a_loop() -> i64 { looped(T::P(2, 3)) }

fn early(t: T) -> i64 {
    let r: i64 = match t { T::P(t, u) => { return t + u * 10; }, T::N => 0 }
    r
}
pub fn early_return() -> i64 { early(T::P(2, 3)) }

fn nested(w: W) -> i64 {
    match w { W::One(w) => match w { T::P(w, b) => w + b, T::N => 1 }, W::Z => 0 }
}
pub fn match_in_match() -> i64 { nested(W::One(T::P(16, 9))) }

fn twice(x: i64) -> i64 { x * 2 }
fn passed(t: T) -> i64 { twice(match t { T::P(t, u) => t + u, T::N => 0 }) }
pub fn as_argument() -> i64 { passed(T::P(2, 3)) }

pub fn unsigned_payload() -> i64 {
    let o: Option<u64> = Some(18446744073709551615)
    match o { Some(o) if o < 1 => 1, Some(v) => { if v > 5 { 7 } else { 8 } }, None => 0 }
}

fn named(v: V) -> i64 { match v { V.Two { x: v, y: k } => v * 10 + k, V.E => 0 } }
pub fn named_fields() -> i64 { named(V.Two { x: 4, y: 2 }) }


// Right before and after: one slot and nothing read afterwards.
pub fn one_slot() -> i64 {
    let q: Option<i64> = Some(4)
    let s: i64 = match q { Some(q) if q > 1 => q, _ => 0, }
    let t: i64 = match q { Some(q) => q, None => 0, }
    s * 10 + t
}
"#;

// A function of the module keeps a call of its name, also when a variant has the name.
const SRC_FUNCTIONS: &str = r#"
enum S { Sq(i64), E }
enum Z { Sq(i64), F }
pub fn call_is_the_function() -> i64 { Sq(4) }
pub fn matched_call() -> i64 { match Sq(4) { 5 => 21, _ => 0 } }
fn Sq(r: i64) -> i64 { r + 1 }
pub fn qualified_is_the_variant() -> i64 {
    match S::Sq(4) { S::Sq(v) => v * 10 + Sq(0), S::E => 0 }
}
"#;

// A `Result` or `Option` of the program without a payload is compared by its value.
const SRC_OWN: &str = r#"
enum Result { Pass, Fail }
pub fn own_equality() -> i64 {
    let a = Result::Pass
    let b = Result::Pass
    let c = Result::Fail
    let x: i64 = if a == b { 7 } else { 3 }
    let y: i64 = if a != c { 20 } else { 40 }
    x + y
}

fn pick(a: Result) -> i64 { match a { Result::Pass => 1, Result::Fail => 2 } }
pub fn own_match() -> i64 { pick(Result::Fail) * 10 + pick(Result::Pass) }

pub fn beside_the_built_in() -> i64 {
    let o: Option<i64> = Some(30)
    let r = Result::Pass
    let k: i64 = match o { Some(v) => v, None => 0 }
    if r == Result::Pass { k + 2 } else { k }
}
"#;

// mindc_bin() provided by tests/common (CARGO_BIN_EXE_mindc — staleness-free)

/// Build `src` as a shared library, call each function and compare it with its value.
fn check(name: &str, src_text: &str, expected: &[(&str, i64)]) {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("match_scrutinee_once", "mindc not found; skipping");
        return;
    }
    let dir = common::scratch_dir("match_scrutinee_once");
    let src = dir.join(format!("mind_{name}.mind"));
    let so = dir.join(format!("mind_{name}.so"));
    std::fs::write(&src, src_text).expect("write src");

    let out = Command::new(&mindc)
        .args([src.to_str().unwrap(), "--emit-shared", so.to_str().unwrap()])
        .output()
        .expect("run mindc");
    if !crate::common::gate::compiled("match_scrutinee_once", &out) {
        return;
    }

    let mut py = format!(
        "import ctypes\nlib = ctypes.CDLL(r'{}')\nbad = []\n",
        so.to_string_lossy()
    );
    for (function, value) in expected {
        py.push_str(&format!(
            "f = lib.{function}; f.restype = ctypes.c_int64; r = f()\n\
             if r != {value}: bad.append('{function}=' + str(r))\n"
        ));
    }
    py.push_str("assert not bad, bad\n");
    let out = Command::new("python3")
        .args(["-c", &py])
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "{name} failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn match_scrutinee_evaluated_once() {
    check(
        "match_scrutinee_once",
        SRC,
        &[
            ("scrut_once", 2001),
            ("scrut_once_payload", 441),
            ("nested_scrut", 770101),
            ("scrut_pure", 200),
        ],
    );
}

#[test]
fn a_payload_with_the_name_of_the_matched_value() {
    check(
        "match_payload_names",
        SRC_NAMES,
        &[
            ("guard_falls", 40),
            ("two_slots", 203),
            ("in_a_loop", 15),
            ("early_return", 32),
            ("match_in_match", 25),
            ("as_argument", 10),
            ("unsigned_payload", 7),
            ("named_fields", 42),
            ("one_slot", 44),
        ],
    );
}

#[test]
fn a_function_with_the_name_of_a_variant() {
    check(
        "match_function_names",
        SRC_FUNCTIONS,
        &[
            ("call_is_the_function", 5),
            ("matched_call", 21),
            ("qualified_is_the_variant", 41),
        ],
    );
}

#[test]
fn an_own_result_enum_without_payload() {
    check(
        "match_own_result",
        SRC_OWN,
        &[
            ("own_equality", 27),
            ("own_match", 21),
            ("beside_the_built_in", 32),
        ],
    );
}
