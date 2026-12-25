// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An address from `__mind_alloc` that leaves its `region` is refused with
//! `safety::region_escape`, at the line where it leaves.
//!
//! Each form is one way for the address of a block to leave; 307 is the value that the block
//! holds, and what the form gives once it is lowered.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test region_raw_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "region_leaves/refused_at.rs"]
mod refused_at;
use common::project_parity::unused_names;
use refused_at::assert_leaves_refused;

const DECLS: &str = "struct H { f: i64 }
fn one() -> i64 { return 1 }
";

/// The functions with a region that only one form calls each: each one is refused by itself.
const HELPERS: &[(&str, &str)] = &[
    (
        "mk(",
        "fn mk() -> i64 { return region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n p } }\n",
    ),
    (
        "put(",
        "fn put(h: H) -> i64 { region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n h.f = p }\n return 0 }\n",
    ),
];

/// The name of a form, the statements that return what the address holds, and the text of the line
/// where the address leaves.
const FORMS: &[(&str, &str, &str)] = &[
    (
        "assign",
        "let mut w: i64 = 0\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n w = p }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "field",
        "let mut h: H = H { f: 0 }\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n h.f = p }\n let w: i64 = h.f\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "element",
        "let mut o: array<i64> = [0]\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n o[0] = p }\n let w: i64 = o.get(0)\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "copy",
        "let w: i64 = region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n let c: i64 = p\n c }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "return_region",
        "let w: i64 = mk()\n return __mind_load_i64(w)",
        "fn mk()",
    ),
    (
        "if_body",
        "let mut r: i64 = 0\n if one() == 1 { let w: i64 = region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n p }\n r = __mind_load_i64(w) }\n return r",
        "region {",
    ),
    (
        "while_body",
        "let mut r: i64 = 0\n let mut i: i64 = 0\n while i < 1 { let w: i64 = region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n p }\n r = __mind_load_i64(w)\n i = i + 1 }\n return r",
        "region {",
    ),
    (
        "for_body",
        "let mut r: i64 = 0\n for i in 0..1 { let w: i64 = region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n p }\n r = __mind_load_i64(w) }\n return r",
        "region {",
    ),
    (
        "match_arm",
        "let mut r: i64 = 0\n match one() { 1 => { let w: i64 = region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n p }\n r = __mind_load_i64(w) }\n _ => { r = 0 } }\n return r",
        "region {",
    ),
    (
        "assign_direct",
        "let mut w: i64 = 0\n region { w = __mind_alloc(16)\n __mind_store_i64(w, 307) }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "assign_in_if",
        "let mut w: i64 = 0\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n if one() == 1 { w = p } }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "two_copies",
        "let mut w: i64 = 0\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n let c: i64 = p\n let d: i64 = c\n w = d }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "copy_by_store",
        "let mut w: i64 = 0\n region { let mut q: i64 = 0\n q = __mind_alloc(16)\n __mind_store_i64(q, 307)\n w = q }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "nested_region",
        "let mut r: i64 = 0\n region { let mut w: i64 = 0\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n w = p }\n r = __mind_load_i64(w) }\n return r",
        "region { let p",
    ),
    (
        "loop_name",
        "let mut w: i64 = 0\n let mut i: i64 = 0\n while i < 3 { i = i + 1\n region { let p: i64 = __mind_alloc(16)\n __mind_store_i64(p, 307)\n w = p } }\n return __mind_load_i64(w)",
        "region {",
    ),
    (
        "param_field",
        "let mut h: H = H { f: 0 }\n let u: i64 = put(h)\n let w: i64 = h.f\n return __mind_load_i64(w)",
        "fn put(",
    ),
];

#[test]
fn an_address_that_leaves_its_region_is_refused() {
    let names = unused_names();
    for (name, body, marker) in FORMS {
        let helpers: String = HELPERS
            .iter()
            .filter(|(call, _)| body.contains(&format!(" {call}")))
            .map(|(_, text)| *text)
            .collect();
        let main = format!(
            "{DECLS}{helpers}fn form() -> i64 {{\n{names} {body}\n}}\nfn score() -> i64 {{\n \
             if form() == 307 {{ return 1 }}\n return 0\n}}\n"
        );
        assert_leaves_refused(&format!("region_raw_{name}"), &main, marker, 307);
    }
}
