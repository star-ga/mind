// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The bool value-form probe table of `mlir_bool_merge_width_run`: one row per
//! form, each a `bool` program, its `i64` control and a Rust oracle.

/// The reproducer, verbatim.
pub const REPRO: &str = "fn pick(fault: bool, sel: bool, x: i64) -> i64 {\n    let c: i64 = if (if sel {!fault} else {fault}) {-1} else {x};\n    c\n}\n\npub fn main() -> i64 {\n    pick(false, true, 7)\n}\n";
/// Its `i64` control, verbatim.
pub const CONTROL: &str = "fn pick(fault: i64, sel: i64, x: i64) -> i64 {\n    let f: i64 = if sel == 1 {1 - fault} else {fault};\n    let c: i64 = if f == 1 {-1} else {x};\n    c\n}\n\npub fn main() -> i64 {\n    pick(0, 1, 7)\n}\n";

/// OPEN, a different site: a loop-carried bool whose body value is a physical
/// `i1` (`t = !t`) is passed raw on the `while` back edge into an `i64` header
/// block argument (the entry edge is widened already; `break` / `continue`
/// edges are not checked here). This pins the fault so a fix cannot land
/// without moving this row into `PROBES`.
// deferred: row I1-WHILE-BOOL-CARRY (release 0.10.7, owner mind-mlir-lowering): widen the
// post-body value on the back edge like the entry edge -- upgrade path: fix in the `while`
// lowering (lowering.rs), move the source below into `PROBES` as `while_carry`, delete the
// test that pins it.
pub const OPEN_WHILE_CARRY: &str = "pub fn f(a: bool, b: bool, x: i64) -> i64 { let mut t: bool = a; let mut i: i64 = 0; while i < 3 { t = !t; i = i + 1; } if t { x } else { 0 - x } }\n";

pub type Oracle = fn(bool, bool, i64) -> bool;

/// (name, prelude, bool body, i64-control prelude, i64-control body, oracle).
/// Every entry defines `pub fn f(a, b, x) -> i64` returning `x` when the oracle
/// holds and `0 - x` otherwise. The control spells every bool as an `i64` 0/1.
pub struct Probe {
    pub name: &'static str,
    pub pre: &'static str,
    pub body: &'static str,
    pub cpre: &'static str,
    pub cbody: &'static str,
    pub oracle: Oracle,
}

#[rustfmt::skip]
pub const PROBES: &[Probe] = &[
    Probe { name: "param", pre: "", body: "if a { x } else { 0 - x }", cpre: "", cbody: "if a == 1 { x } else { 0 - x }", oracle: |a, _, _| a },
    Probe { name: "let", pre: "", body: "let t: bool = a; if t { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = a; if t == 1 { x } else { 0 - x }", oracle: |a, _, _| a },
    Probe { name: "call", pre: "fn id(v: bool) -> bool { v }\n", body: "if id(a) { x } else { 0 - x }", cpre: "fn id(v: i64) -> i64 { v }\n", cbody: "if id(a) == 1 { x } else { 0 - x }", oracle: |a, _, _| a },
    Probe { name: "call_neg", pre: "fn ng(v: bool) -> bool { !v }\n", body: "if ng(a) { x } else { 0 - x }", cpre: "fn ng(v: i64) -> i64 { 1 - v }\n", cbody: "if ng(a) == 1 { x } else { 0 - x }", oracle: |a, _, _| !a },
    Probe { name: "call_merge_ret", pre: "fn g(p: bool, q: bool) -> bool { if q { !p } else { p } }\n", body: "if g(a, b) { x } else { 0 - x }", cpre: "fn g(p: i64, q: i64) -> i64 { if q == 1 { 1 - p } else { p } }\n", cbody: "if g(a, b) == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { !a } else { a } },
    Probe { name: "field", pre: "struct F { on: bool }\n", body: "let s = F { on: a }; if s.on { x } else { 0 - x }", cpre: "struct F { on: i64 }\n", cbody: "let s = F { on: a }; if s.on == 1 { x } else { 0 - x }", oracle: |a, _, _| a },
    Probe { name: "field_neg", pre: "struct F { on: bool }\n", body: "let s = F { on: a }; if !s.on { x } else { 0 - x }", cpre: "struct F { on: i64 }\n", cbody: "let s = F { on: a }; if s.on == 0 { x } else { 0 - x }", oracle: |a, _, _| !a },
    Probe { name: "neg", pre: "", body: "if !a { x } else { 0 - x }", cpre: "", cbody: "if a == 0 { x } else { 0 - x }", oracle: |a, _, _| !a },
    Probe { name: "neg_neg", pre: "", body: "if !(!a) { x } else { 0 - x }", cpre: "", cbody: "if 1 - (1 - a) == 1 { x } else { 0 - x }", oracle: |a, _, _| a },
    Probe { name: "neg_let", pre: "", body: "let n: bool = !a; if n { x } else { 0 - x }", cpre: "", cbody: "let n: i64 = 1 - a; if n == 1 { x } else { 0 - x }", oracle: |a, _, _| !a },
    Probe { name: "nest_neg_then", pre: "", body: "if (if b { !a } else { a }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { 1 - a } else { a }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { !a } else { a } },
    Probe { name: "nest_neg_else", pre: "", body: "if (if b { a } else { !a }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { a } else { 1 - a }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { a } else { !a } },
    Probe { name: "nest_params", pre: "", body: "if (if b { a } else { b }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { a } else { b }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { a } else { b } },
    Probe { name: "nest_lit", pre: "", body: "if (if b { a } else { true }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { a } else { 1 }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { a } else { true } },
    Probe { name: "nest_cmp_then", pre: "", body: "if (if b { x > 3 } else { a }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { if x > 3 { 1 } else { 0 } } else { a }; if t == 1 { x } else { 0 - x }", oracle: |a, b, x| if b { x > 3 } else { a } },
    Probe { name: "nest_cmp_else", pre: "", body: "if (if b { a } else { x > 3 }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { a } else { if x > 3 { 1 } else { 0 } }; if t == 1 { x } else { 0 - x }", oracle: |a, b, x| if b { a } else { x > 3 } },
    Probe { name: "nest_let", pre: "", body: "let t: bool = if b { !a } else { a }; if t { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { 1 - a } else { a }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { !a } else { a } },
    Probe { name: "nest_call", pre: "fn id(v: bool) -> bool { v }\n", body: "if (if b { id(a) } else { !a }) { x } else { 0 - x }", cpre: "fn id(v: i64) -> i64 { v }\n", cbody: "let t: i64 = if b == 1 { id(a) } else { 1 - a }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { a } else { !a } },
    Probe { name: "nest_field", pre: "struct F { on: bool }\n", body: "let s = F { on: a }; if (if b { s.on } else { !s.on }) { x } else { 0 - x }", cpre: "struct F { on: i64 }\n", cbody: "let s = F { on: a }; let t: i64 = if b == 1 { s.on } else { 1 - s.on }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { a } else { !a } },
    Probe { name: "nest_deep", pre: "", body: "if (if b { if a { !b } else { a } } else { !a }) { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if b == 1 { if a == 1 { 1 - b } else { a } } else { 1 - a }; if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { if a { !b } else { a } } else { !a } },
    Probe { name: "and_ab", pre: "", body: "if a && b { x } else { 0 - x }", cpre: "", cbody: "if a == 1 && b == 1 { x } else { 0 - x }", oracle: |a, b, _| a && b },
    Probe { name: "and_ba", pre: "", body: "if b && a { x } else { 0 - x }", cpre: "", cbody: "if b == 1 && a == 1 { x } else { 0 - x }", oracle: |a, b, _| a && b },
    Probe { name: "or_ab", pre: "", body: "if a || b { x } else { 0 - x }", cpre: "", cbody: "if a == 1 || b == 1 { x } else { 0 - x }", oracle: |a, b, _| a || b },
    Probe { name: "or_ba", pre: "", body: "if b || a { x } else { 0 - x }", cpre: "", cbody: "if b == 1 || a == 1 { x } else { 0 - x }", oracle: |a, b, _| a || b },
    Probe { name: "and_neg_l", pre: "", body: "if !a && b { x } else { 0 - x }", cpre: "", cbody: "if a == 0 && b == 1 { x } else { 0 - x }", oracle: |a, b, _| !a && b },
    Probe { name: "and_neg_r", pre: "", body: "if a && !b { x } else { 0 - x }", cpre: "", cbody: "if a == 1 && b == 0 { x } else { 0 - x }", oracle: |a, b, _| a && !b },
    Probe { name: "or_neg_l", pre: "", body: "if !a || b { x } else { 0 - x }", cpre: "", cbody: "if a == 0 || b == 1 { x } else { 0 - x }", oracle: |a, b, _| !a || b },
    Probe { name: "or_neg_r", pre: "", body: "if a || !b { x } else { 0 - x }", cpre: "", cbody: "if a == 1 || b == 0 { x } else { 0 - x }", oracle: |a, b, _| a || !b },
    Probe { name: "and_cmp_l", pre: "", body: "if x > 3 && a { x } else { 0 - x }", cpre: "", cbody: "if x > 3 && a == 1 { x } else { 0 - x }", oracle: |a, _, x| x > 3 && a },
    Probe { name: "and_cmp_r", pre: "", body: "if a && x > 3 { x } else { 0 - x }", cpre: "", cbody: "if a == 1 && x > 3 { x } else { 0 - x }", oracle: |a, _, x| a && x > 3 },
    Probe { name: "or_cmp_l", pre: "", body: "if x > 3 || a { x } else { 0 - x }", cpre: "", cbody: "if x > 3 || a == 1 { x } else { 0 - x }", oracle: |a, _, x| x > 3 || a },
    Probe { name: "or_cmp_r", pre: "", body: "if a || x > 3 { x } else { 0 - x }", cpre: "", cbody: "if a == 1 || x > 3 { x } else { 0 - x }", oracle: |a, _, x| a || x > 3 },
    Probe { name: "and_or_let", pre: "", body: "let t: bool = a && b; let u: bool = a || b; if t || !u { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = if a == 1 && b == 1 { 1 } else { 0 }; let u: i64 = if a == 1 || b == 1 { 1 } else { 0 }; if t == 1 || u == 0 { x } else { 0 - x }", oracle: |a, b, _| (a && b) || !(a || b) },
    Probe { name: "match_arm", pre: "", body: "let t: bool = match x { 7 => a, _ => !a }; if t { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = match x { 7 => a, _ => 1 - a }; if t == 1 { x } else { 0 - x }", oracle: |a, _, x| if x == 7 { a } else { !a } },
    Probe { name: "match_arm_neg", pre: "", body: "let t: bool = match x { 7 => !a, _ => a }; if t { x } else { 0 - x }", cpre: "", cbody: "let t: i64 = match x { 7 => 1 - a, _ => a }; if t == 1 { x } else { 0 - x }", oracle: |a, _, x| if x == 7 { !a } else { a } },
    Probe { name: "match_scrut", pre: "", body: "match a { true => x, false => 0 - x }", cpre: "", cbody: "match a { 1 => x, _ => 0 - x }", oracle: |a, _, _| a },
    Probe { name: "match_scrut_neg", pre: "", body: "match !a { true => x, false => 0 - x }", cpre: "", cbody: "match 1 - a { 1 => x, _ => 0 - x }", oracle: |a, _, _| !a },
    Probe { name: "assign_neg", pre: "", body: "let mut t: bool = a; if b { t = !a; } if t { x } else { 0 - x }", cpre: "", cbody: "let mut t: i64 = a; if b == 1 { t = 1 - a; } if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { !a } else { a } },
    Probe { name: "assign_neg_init", pre: "", body: "let mut t: bool = !a; if b { t = a; } if t { x } else { 0 - x }", cpre: "", cbody: "let mut t: i64 = 1 - a; if b == 1 { t = a; } if t == 1 { x } else { 0 - x }", oracle: |a, b, _| if b { a } else { !a } },
    Probe { name: "while_cond_neg", pre: "", body: "let mut t: bool = a; let mut n: i64 = 0; while !t { n = n + 1; t = true; } if n > 0 { x } else { 0 - x }", cpre: "", cbody: "let mut t: i64 = a; let mut n: i64 = 0; while t == 0 { n = n + 1; t = 1; } if n > 0 { x } else { 0 - x }", oracle: |a, _, _| !a },
    Probe { name: "ret_both_value", pre: "fn g(p: bool, q: bool, y: i64) -> bool { if y > 3 { return p & q; } else { return p | q; } }\n", body: "if g(a, b, x) { x } else { 0 - x }", cpre: "fn g(p: i64, q: i64, y: i64) -> i64 { if y > 3 { return p * q; } else { return p + q - p * q; } }\n", cbody: "if g(a, b, x) == 1 { x } else { 0 - x }", oracle: |a, b, x| if x > 3 { a && b } else { a || b } },
    Probe { name: "ret_both_assign", pre: "", body: "let mut t: bool = a; if x > 3 { t = a & b; return if t { x } else { 0 - x }; } else { t = a | b; return if t { x } else { 0 - x }; } if t { x } else { 0 - x }", cpre: "", cbody: "let mut t: i64 = a; if x > 3 { t = a * b; return if t == 1 { x } else { 0 - x }; } else { t = a + b - a * b; return if t == 1 { x } else { 0 - x }; } if t == 1 { x } else { 0 - x }", oracle: |a, b, x| if x > 3 { a && b } else { a || b } },
    Probe { name: "ret_then_assign", pre: "", body: "let mut t: bool = a; if x > 3 { t = a & b; return if t { x } else { 0 - x }; } if t { x } else { 0 - x }", cpre: "", cbody: "let mut t: i64 = a; if x > 3 { t = a * b; return if t == 1 { x } else { 0 - x }; } if t == 1 { x } else { 0 - x }", oracle: |a, b, x| if x > 3 { a && b } else { a } },
];
