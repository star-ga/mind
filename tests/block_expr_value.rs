// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A block is an expression, and its tail expression is its value (row 193,
//! MINDC-BLOCK-EXPR).
//!
//! The specification (`spec/v1.0/grammar-syntax.ebnf`, `BlockExpression` and
//! `Block`) lets `let v = { stmts; tail };` bind the tail of the block. A `{` in
//! expression position was only a map or set literal, so the form failed with
//! "expected '}'" (a block that starts with `let`) or bound a set handle (a
//! block of one expression).
//!
//! The first half pins the parse: what a brace is, by its first tokens. The
//! second half runs each program on four routes (`mindc check`, the MLIR
//! executable, the native executable, the `mindc test` evaluator). The native
//! route is pinned per row: it runs and agrees, or it names the `lane.` key that
//! refuses the form (`lane.source.block`: the native lane has no block expression).

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::legs::{self, Native};
use libmind::ast::Node;
use libmind::parser;

const TARGET: &str = "block_expr_value";
const PRELUDE: &str = "fn double(x: i64) -> i64 { return x * 2; }\n";

/// The node bound by `let v = <braces>;` in a one-function program.
fn bound(braces: &str) -> Node {
    let src = format!(
        "fn f() -> i64 {{\n    let mut s: i64 = 0;\n    let v = {braces};\n    return 0;\n}}\n"
    );
    let module = parser::parse(&src).unwrap_or_else(|e| panic!("`{braces}` did not parse: {e:?}"));
    let Some(Node::FnDef(def, _)) = module.items.into_iter().next() else {
        panic!("no function in the module");
    };
    match def.body.into_iter().nth(1) {
        Some(Node::Let { value, .. }) => *value,
        other => panic!("the second statement is not a let: {other:?}"),
    }
}

fn kind(node: &Node) -> &'static str {
    match node {
        Node::Block { .. } => "block",
        Node::SetLit { .. } => "set",
        Node::MapLit { .. } => "map",
        _ => "other",
    }
}

#[test]
fn a_brace_that_starts_with_a_statement_is_a_block() {
    assert_eq!(kind(&bound("{ let a: i64 = 1; a + 1 }")), "block");
    assert_eq!(kind(&bound("{ for k in 0..3 { s = s + k; } s }")), "block");
    assert_eq!(kind(&bound("{ if s > 0 { s = 1; } s }")), "block");
}

#[test]
fn a_literal_may_start_with_if_region_or_the_name_print() {
    assert_eq!(kind(&bound("{ if s > 0 { 1 } else { 2 }, 5 }")), "set");
    assert_eq!(kind(&bound("{ if s > 0 { 1 } else { 2 }, }")), "set");
    assert_eq!(kind(&bound("{ if s > 0 { 1 } else { 2 }: 5 }")), "map");
    assert_eq!(kind(&bound("{ region { s + 1 }, 5 }")), "set");
    assert_eq!(kind(&bound("{ print, 5 }")), "set");
    assert_eq!(kind(&bound("{ print: 5 }")), "map");
    // the `:` or `,` of a second statement is not the brace's own
    assert_eq!(
        kind(&bound("{ if s > 0 { s = 1; } let y = 3; y }")),
        "block"
    );
    assert_eq!(kind(&bound("{ region { s = 1; } let y = 3; y }")), "block");
    assert_eq!(kind(&bound("{ print(s)\n let y: i64 = 3; y }")), "block");
    // a name is no statement, a statement word with its own form is one
    assert_eq!(kind(&bound("{ loop, 5 }")), "set");
    assert_eq!(kind(&bound("{ assert: 5 }")), "map");
    assert_eq!(kind(&bound("{ loop { break; } s }")), "block");
    assert_eq!(kind(&bound("{ assert s == 0, \"no\"; s }")), "block");
    // a `(` right behind a `}` is no call: a second statement
    assert_eq!(kind(&bound("{ if s > 0 { s = 1; } (s) }")), "block");
    assert_eq!(kind(&bound("{ ''', 5 }")), "set");
}

#[test]
fn a_brace_with_a_statement_separator_is_a_block() {
    assert_eq!(kind(&bound("{ s = s + 1; s }")), "block");
    assert_eq!(kind(&bound("{ s = s + 1 }")), "block");
    assert_eq!(kind(&bound("{ double(s); s }")), "block");
}

#[test]
fn a_brace_of_one_expression_is_a_block() {
    // `tests/one_in_braces_run.rs` has the places where it is a set of one element
    assert_eq!(kind(&bound("{ 1 + 1 }")), "block");
    assert_eq!(kind(&bound("{ s }")), "block");
    assert_eq!(kind(&bound("{ if s > 0 { 1 } else { 2 } }")), "block");
    assert_eq!(kind(&bound("{ if s > 0 { 1 } else { 2 } + 1 }")), "block");
    assert_eq!(kind(&bound("{ region { s + 1 } }")), "block");
    assert_eq!(kind(&bound("{ print }")), "block");
    assert_eq!(kind(&bound("{ s; }")), "block");
}

#[test]
fn the_map_and_set_literals_are_unchanged() {
    assert_eq!(kind(&bound("{}")), "map");
    assert_eq!(kind(&bound("{ 1: 2 }")), "map");
    assert_eq!(kind(&bound("{ 1: 2, 3: 4 }")), "map");
    assert_eq!(kind(&bound("{ 1, 2 }")), "set");
    assert_eq!(kind(&bound("{ 1, 2, }")), "set");
    // a set of one element keeps its trailing comma
    assert_eq!(kind(&bound("{ s, }")), "set");
}

#[test]
fn the_first_element_decides_not_a_later_token() {
    // a comma or colon inside a group, a string or a comment is not the brace's own
    assert_eq!(kind(&bound("{ f(1, 2) }")), "block");
    assert_eq!(kind(&bound("{ [1, 2] }")), "block");
    assert_eq!(kind(&bound("{ (1, 2) }")), "block");
    assert_eq!(kind(&bound("{ \"a:b,c\" }")), "block");
    assert_eq!(kind(&bound("{ // a, b: c\n 1 }")), "block");
    assert_eq!(kind(&bound("{ s == 1 }")), "block");
    assert_eq!(kind(&bound("{ s != 1 }")), "block");
    assert_eq!(kind(&bound("{ s <= 1 }")), "block");
    // a literal whose first element holds a group keeps its form
    assert_eq!(kind(&bound("{ f(1, 2): 3 }")), "map");
    assert_eq!(kind(&bound("{ f(1, 2), 3 }")), "set");
    assert_eq!(kind(&bound("{ \"a\": 1 }")), "map");
}

fn main_src(body: &str) -> String {
    format!("{PRELUDE}fn main() -> i64 {{\n{body}}}\n")
}

fn test_src(body: &str, want: i64) -> String {
    format!(
        "{PRELUDE}fn body() -> i64 {{\n{body}}}\n\n#[test]\nfn test_body() {{\n    let r: i64 = body();\n    assert r == {want};\n}}\n"
    )
}

fn native_word(n: &Native) -> String {
    match n {
        Native::Ran(_) => "ran".to_string(),
        Native::Refused(k) => format!("refused:{k}"),
        Native::Failed(_) => "failed".to_string(),
    }
}

/// Run one row on every route. `native` is `ran` or `refused:<lane key>`.
fn row(stem: &str, body: &str, want: i64, native: &str) {
    let (rc, out) = legs::check(TARGET, stem, &main_src(body));
    assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{out}");

    if let Some(code) = legs::mlir_exit(TARGET, stem, &main_src(body)) {
        assert_eq!(i64::from(code), want, "{stem}: MLIR executable value");
    }

    let verdict = legs::native(TARGET, stem, &main_src(body));
    if let Native::Ran(code) = &verdict {
        assert_eq!(i64::from(*code), want, "{stem}: native image value");
    }
    println!("NATIVE {stem} {verdict:?}");
    assert_eq!(
        native_word(&verdict),
        native,
        "{stem}: native route: {verdict:?}"
    );

    let (rc, out) = legs::eval_test(TARGET, stem, &test_src(body, want));
    assert_eq!(rc, 0, "{stem}: mindc test failed:\n{out}");
    assert!(
        out.contains("1 passed; 0 failed"),
        "{stem}: mindc test ran no test:\n{out}"
    );
}

/// A refused program: `mindc check` ends with status 1 and says `needle`.
fn refused(stem: &str, body: &str, needle: &str) {
    let (rc, out) = legs::check(TARGET, stem, &main_src(body));
    assert_eq!(rc, 1, "{stem}: want a refusal with status 1:\n{out}");
    assert!(out.contains(needle), "{stem}: no `{needle}` in:\n{out}");
}

#[test]
fn block_with_a_local_and_a_tail() {
    row(
        "local_tail",
        "    let v: i64 = {\n        let a: i64 = 3;\n        a + 1\n    };\n    return v;\n",
        4,
        "refused:lane.source.block",
    );
}

#[test]
fn braces_of_one_expression_are_a_set() {
    // one element, and it is 7; the evaluator of `mindc test` has no set literal
    let body = "    let s: set<i64> = { 7 };\n    return s.len() * 10 + s.contains(7);\n";
    let (rc, out) = legs::check(TARGET, "one_expr", &main_src(body));
    assert_eq!(rc, 0, "mindc check refused the program:\n{out}");
    if let Some(code) = legs::mlir_exit(TARGET, "one_expr", &main_src(body)) {
        assert_eq!(code, 11, "MLIR executable value");
    }
    let native = native_word(&legs::native(TARGET, "one_expr", &main_src(body)));
    assert_eq!(native, "refused:lane.source.set");
}

#[test]
fn block_with_a_loop_and_an_accumulator() {
    // 0 + 1 + 2 + 3
    row(
        "loop_acc",
        "    let c: i64 = 4;\n    let v: i64 = {\n        let mut t: i64 = 0;\n        for k in 0..c {\n            t = t + k;\n        }\n        t\n    };\n    return v;\n",
        6,
        "refused:lane.source.block",
    );
}

#[test]
fn block_that_fills_a_buffer_and_yields_it() {
    // the shape of the report: `{ let mut tmp = buffer(c); for ... { tmp[k] = v }; tmp }`
    // element 2 of 0, 3, 6, 9
    row(
        "buffer",
        "    let c: i64 = 4;\n    let p: i64 = {\n        let q: i64 = __mind_alloc(32);\n        for k in 0..c {\n            __mind_store_i64(q + k * 8, k * 3);\n        }\n        q\n    };\n    return __mind_load_i64(p + 16);\n",
        6,
        "refused:lane.source.block",
    );
}

#[test]
fn block_that_assigns_an_outer_variable() {
    // count = 5, v = 10
    row(
        "outer_assign",
        "    let mut count: i64 = 0;\n    let v: i64 = {\n        count = count + 5;\n        count * 2\n    };\n    return count + v;\n",
        15,
        "refused:lane.source.block",
    );
}

#[test]
fn block_local_does_not_shadow_after_the_block() {
    // x stays 1 outside; y = 11
    row(
        "shadow",
        "    let x: i64 = 1;\n    let y: i64 = {\n        let x: i64 = 10;\n        x + 1\n    };\n    return x + y;\n",
        12,
        "refused:lane.source.block",
    );
}

#[test]
fn block_as_a_call_argument() {
    row(
        "call_arg",
        "    let y: i64 = double({ let a: i64 = 2; a + 3 });\n    return y;\n",
        10,
        "refused:lane.source.block",
    );
}

#[test]
fn nested_blocks() {
    row(
        "nested",
        "    let v: i64 = {\n        let a: i64 = {\n            let b: i64 = 2;\n            b + 1\n        };\n        a * 2\n    };\n    return v;\n",
        6,
        "refused:lane.source.block",
    );
}

#[test]
fn block_as_the_value_of_an_assignment() {
    row(
        "assign_rhs",
        "    let mut r: i64 = 0;\n    r = {\n        let a: i64 = 4;\n        a + 1\n    };\n    return r;\n",
        5,
        "refused:lane.source.block",
    );
}

#[test]
fn block_that_returns_early() {
    row(
        "early_return",
        "    let c: i64 = 2;\n    let v: i64 = {\n        if c > 1 {\n            return 7;\n        }\n        3\n    };\n    return v + 100;\n",
        7,
        "refused:lane.source.block",
    );
}

#[test]
fn block_statement_that_assigns_an_outer_variable() {
    row(
        "stmt_assign",
        "    let mut s: i64 = 0;\n    {\n        s = s + 5;\n    }\n    return s;\n",
        5,
        "refused:lane.source.block",
    );
}

#[test]
fn block_as_the_tail_of_a_function() {
    row(
        "fn_tail",
        "    {\n        let a: i64 = 1;\n        a + 1\n    }\n",
        2,
        "refused:lane.source.block",
    );
}

#[test]
fn nested_blocks_stop_at_the_depth_limit() {
    let open = "{ ".repeat(300);
    let close = " }".repeat(300);
    let body = format!("    let y: i64 = {open}1{close};\n    return y;\n");
    refused("too_deep", &body, "E1108");
}

#[test]
fn a_block_local_does_not_leak() {
    refused(
        "leak",
        "    let y: i64 = {\n        let a: i64 = 1;\n        a\n    };\n    return a + y;\n",
        "unknown identifier",
    );
}

#[test]
fn a_block_without_a_tail_is_not_an_integer() {
    // the block ends in a statement: its type is unit (E2001)
    refused(
        "unit_block",
        "    let y: i64 = {\n        let a: i64 = 1;\n    };\n    return y;\n",
        "E2001",
    );
}

#[test]
fn an_unclosed_block_is_refused() {
    refused(
        "unclosed",
        "    let y: i64 = {\n        let a: i64 = 1;\n        a\n    return y;\n",
        "expected '}'",
    );
}

#[test]
fn the_formatter_keeps_a_block_value_and_is_idempotent() {
    let src = "fn main() -> i64 {\n    let c: i64 = 4;\n    let v: i64 = { let mut t: i64 = 0; for k in 0..c { t = t + k; } t };\n    return v;\n}\n";
    let (text, again) = legs::fmt_roundtrip(TARGET, "fmt_block", src);
    assert!(
        text.contains("let v: i64 = {\n"),
        "block kept as a value:\n{text}"
    );
    assert_eq!(again, 0, "mindc fmt --check on the formatted text:\n{text}");
    let (rc, out) = legs::check(TARGET, "fmt_block_check", &text);
    assert_eq!(rc, 0, "the formatted text must check:\n{out}");
    // braces with one expression stay as written, a block or a set: the comma stays, none is added
    for (name, set, want) in [
        ("fmt_set", "{ 1, }", "let s = {1,};"),
        ("fmt_set_no_comma", "{ 1 }", "let s = {1};"),
    ] {
        let main = format!("fn main() -> i64 {{\n    let s = {set};\n    return 0;\n}}\n");
        let (text, again) = legs::fmt_roundtrip(TARGET, name, &main);
        assert!(text.contains(want), "{text}");
        assert_eq!(again, 0, "{text}");
    }
}
