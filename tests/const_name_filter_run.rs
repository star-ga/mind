// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The self-hosted compiler asks `const_name_may` before it reads all tokens of a program for the
//! declaration of a constant. A parse has a table of the names of its constants, and where that
//! table does not know a name nothing is read: `Vec` and each other type name is no constant. Only
//! a fragment, which has no table, is read for a name that starts with a capital letter.
//!
//! The type `*const u8` declares no constant: with a row for `u8` in the table, each `u8` of a cast
//! would be searched in the whole program.
//!
//! Each program is the text of one function of the compiler with a stand-in for each function that
//! it calls. In the first one a stream of one word has a table, which knows the names of four
//! bytes, and an empty one has none. In the second one a token is its kind and its span.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_name_filter_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::gives;

const FILTER: &str = include_str!("../examples/mindc_mind/nb_parse_const.mind");
const TABLE: &str = include_str!("../examples/mindc_mind/nb_const_names.mind");

/// The text of the function `name` in `part`.
fn text_of<'a>(part: &'a str, name: &str) -> &'a str {
    let start = part.find(&format!("pub fn {name}(")).expect("the function");
    let text = &part[start..];
    &text[..text.find("\n}\n").expect("its end") + 3]
}

const STAND_INS: &str = "import std.vec;
import std.string;
fn load_byte(buf: i64, at: i64) -> i64 { return __mind_load_i8(buf + at) & 255; }
fn cn_table(toks: Vec) -> i64 { return vec_len(toks); }
fn cn_is_const(toks: Vec, buf: i64, lo: i64, hi: i64) -> i64 {
    if vec_len(toks) == 1 { if hi - lo == 4 { return 1; } }
    return 0;
}
";

const ASKS: &str = "
fn ask(toks: Vec) -> i64 {
    let buf: i64 = string_addr(\"Kept Vec other\");
    print(const_name_may(toks, buf, 0, 4));
    print(const_name_may(toks, buf, 5, 8));
    print(const_name_may(toks, buf, 9, 14));
    return 0;
}
fn main() -> i64 {
    let none: Vec = vec_new();
    let table: Vec = vec_push(vec_new(), 7);
    let _t: i64 = ask(table);
    return ask(none);
}
";

#[test]
fn a_name_that_the_table_does_not_know_is_not_searched() {
    let program = format!("{STAND_INS}{}{ASKS}", text_of(FILTER, "const_name_may"));
    gives("const_name_may", &program, &[], "1 0 0 1 1 0");
}

const TOKENS: &str = "import std.vec;
import std.string;
fn tk_ident() -> i64 { return 1; }
fn tk_star() -> i64 { return 14; }
fn tok_kind(toks: Vec, i: i64) -> i64 {
    if i < 0 { return 0; }
    if i * 3 + 2 >= vec_len(toks) { return 0; }
    return vec_get(toks, i * 3);
}
fn tok_lo_of(toks: Vec, i: i64) -> i64 { return vec_get(toks, i * 3 + 1); }
fn tok_hi_of(toks: Vec, i: i64) -> i64 { return vec_get(toks, i * 3 + 2); }
fn is_const_kw(buf: i64, lo: i64, hi: i64) -> i64 {
    if (__mind_load_i8(buf + lo) & 255) == 99 { return 1; }
    return 0;
}
fn cn_add(h: i64, toks: Vec, t: i64) -> i64 { return 1; }
fn nbtb_head() -> i64 { return 32; }
fn cn_decl_visit(d: i64, toks: Vec, buf: i64, p: i64) -> i64 { return d; }
fn token(toks: Vec, kind: i64, lo: i64, hi: i64) -> Vec {
    return vec_push(vec_push(vec_push(toks, kind), lo), hi);
}
";

/// `const Kept :`, `const Kept =`, `* const u8` and `other Kept`, with the rows that each one gives.
const VISITS: &str = "
fn rows(first: i64, last: i64, lo: i64) -> i64 {
    let buf: i64 = string_addr(\"const other\");
    let mut toks: Vec = token(vec_new(), first, 0, 0);
    toks = token(toks, tk_ident(), lo, lo + 5);
    toks = token(toks, tk_ident(), 0, 2);
    toks = token(toks, last, 0, 0);
    let table: i64 = __mind_alloc(80);
    __mind_store_i64(table + 64, 7);
    return cn_visit(table, toks, buf, 0) + cn_visit(table, toks, buf, 1);
}
fn main() -> i64 {
    print(rows(4, 2, 0));
    print(rows(4, 3, 0));
    print(rows(tk_star(), 2, 0));
    print(rows(4, 2, 6));
    return 0;
}
";

#[test]
fn a_pointer_type_puts_no_name_into_the_table() {
    let program = format!("{TOKENS}{}{VISITS}", text_of(TABLE, "cn_visit"));
    gives("cn_visit", &program, &[], "1 1 0 0");
}
