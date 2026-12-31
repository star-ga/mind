// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Unit controls for typed string equality normalization.

use super::*;
use crate::ast::Span;

fn count_calls(node: &Node, name: &str) -> usize {
    let here = matches!(node, Node::Call { callee, .. } if callee == name) as usize;
    here + match node {
        Node::FnDef(fd, _) => fd.body.iter().map(|n| count_calls(n, name)).sum::<usize>(),
        _ => super::super::closures::node_children_ref(node)
            .into_iter()
            .map(|n| count_calls(n, name))
            .sum::<usize>(),
    }
}

fn set_comparison_span(node: &mut Node, replacement: Span) {
    if let Node::Binary {
        op: BinOp::Eq | BinOp::Ne,
        span,
        ..
    } = node
    {
        *span = replacement;
    }
    for child in super::super::closures::node_children_mut(node) {
        set_comparison_span(child, replacement);
    }
}

#[test]
fn rewrites_only_locally_proven_strings() {
    let module = crate::parser::parse(
        r#"fn same() -> i64 {
            let a: string = "a"
            let b: string = "b"
            let local: string = "x"
            if a == b { return 1 }
            if local != "y" { return 2 }
            return 0
        }"#,
    )
    .unwrap();
    let rewritten = normalize(&module).expect("two proven comparisons");
    assert_eq!(
        rewritten
            .items
            .iter()
            .map(|n| count_calls(n, "__mind_string_eq"))
            .sum::<usize>(),
        2
    );
}

#[test]
fn numeric_and_invalidated_facts_are_no_op() {
    let module = crate::parser::parse(
        r#"fn control() -> i64 {
            let value: string = "x"
            value = 7
            if value == "x" { return 1 }
            if 2 != 3 { return 2 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.rewritten.is_none());
    // The reassigned name has no fact, so its comparison with text is refused.
    assert_eq!(analysis.refused.len(), 1);
}

#[test]
fn identical_cross_source_spans_do_not_rewrite_numeric_comparisons() {
    let mut numeric = crate::parser::parse(
        "fn numeric(a: i64, b: i64) -> i64 { if a == b { return 1 }; return 0 }",
    )
    .unwrap();
    let mut textual = crate::parser::parse(
        "fn textual() -> i64 { let a = \"a\"; let b = \"b\"; if a == b { return 1 }; return 0 }",
    )
    .unwrap();
    let shared = Span::new(40, 46);
    set_comparison_span(&mut numeric.items[0], shared);
    set_comparison_span(&mut textual.items[0], shared);
    numeric.items.extend(textual.items);

    let rewritten = normalize(&numeric).expect("the string comparison is proven");
    assert_eq!(count_calls(&rewritten.items[0], "__mind_string_eq"), 0);
    assert_eq!(count_calls(&rewritten.items[1], "__mind_string_eq"), 1);
}

#[test]
fn an_assigned_name_is_never_treated_as_immutable_string_proof() {
    let module = crate::parser::parse(
        r#"fn control(flag: bool) -> i64 {
            let value: string = "x"
            if flag { value = 7; let value: string = "x" }
            if value == "x" { return 1 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.rewritten.is_none());
    assert_eq!(analysis.refused.len(), 1);
}

/// A `string` parameter compared with text was a handle compare that returned
/// false for equal bytes; it is now byte-wise. A numeric value under a string
/// annotation proves nothing, and an integer operand stays a handle test.
#[test]
fn string_parameters_compare_bytes_numeric_annotations_do_not() {
    let module = crate::parser::parse(
        r#"fn control(real: string) -> i64 {
            let fake: string = 7
            if fake == "x" { return 1 }
            if real == 7 { return 2 }
            if real == "x" { return 3 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    let rewritten = analysis
        .rewritten
        .expect("the parameter comparison is typed");
    assert_eq!(count_calls(&rewritten.items[0], "__mind_string_eq"), 1);
    assert_eq!(analysis.refused.len(), 1, "`fake == \"x\"` is refused");
}

#[test]
fn call_results_fields_and_constants_are_typed_strings() {
    let module = crate::parser::parse(
        r#"struct Dec { name: string, n: i64 }
        const MODE: string = "cache"
        fn label() -> string { return "x" }
        fn control(d: Dec, s: string) -> i64 {
            if d.name == "cache" { return 1 }
            if label() != "x" { return 2 }
            if s == MODE { return 3 }
            if d.n == 3 { return 4 }
            if s == 0 { return 5 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.refused.is_empty());
    let rewritten = analysis.rewritten.expect("three typed string comparisons");
    let calls: usize = rewritten
        .items
        .iter()
        .map(|n| count_calls(n, "__mind_string_eq"))
        .sum();
    assert_eq!(calls, 3);
}

#[test]
fn text_against_an_untyped_operand_is_refused() {
    let module = crate::parser::parse(
        r#"const MODE: string = "cache"
        fn control(h: i64, s: string) -> i64 {
            let MODE = 5
            if h == "x" { return 1 }
            if s != MODE { return 2 }
            if h == 0 { return 3 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.rewritten.is_none());
    let ops: Vec<BinOp> = analysis.refused.iter().map(|r| r.op).collect();
    assert_eq!(ops, vec![BinOp::Eq, BinOp::Ne]);
}

#[test]
fn lexical_shadowing_does_not_change_outer_proof() {
    let module = crate::parser::parse(
        r#"fn control() -> i64 {
            let value: string = "outer"
            if true { let value = 7 }
            if value == "outer" { return 1 }
            return 0
        }"#,
    )
    .unwrap();
    let rewritten = normalize(&module).expect("outer immutable string remains proven");
    assert_eq!(count_calls(&rewritten.items[0], "__mind_string_eq"), 1);
}

#[test]
fn string_array_elements_are_typed_strings() {
    let module = crate::parser::parse(
        r#"fn control(parts: array<string>, ns: array<i64>) -> i64 {
            if parts[0] == "a" { return 1 }
            for p in parts {
                if p != "b" { return 2 }
            }
            if ns[0] == 3 { return 3 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.refused.is_empty());
    let rewritten = analysis.rewritten.expect("two element comparisons");
    assert_eq!(count_calls(&rewritten.items[0], "__mind_string_eq"), 2);
}

#[test]
fn a_string_binding_stays_a_string_after_string_assignments() {
    let module = crate::parser::parse(
        r#"fn control(flag: i64, p: string) -> i64 {
            let mut s: string = "abc"
            s = "abd"
            if s != "abc" { return 1 }
            p = "x"
            if p == "x" { return 2 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.refused.is_empty());
    let rewritten = analysis.rewritten.expect("both comparisons stay typed");
    assert_eq!(count_calls(&rewritten.items[0], "__mind_string_eq"), 2);
}

fn string_eq_calls(module: &Module) -> usize {
    module
        .items
        .iter()
        .map(|n| count_calls(n, "__mind_string_eq"))
        .sum()
}

/// The reviewed holes: an unannotated binding of an `if` expression, a field
/// of an indexed struct-array element, and a method call that lowers to a
/// `string_<method>` function. Each compiled to a handle compare.
#[test]
fn if_values_indexed_record_fields_and_method_results_are_strings() {
    let module = crate::parser::parse(
        r#"struct Dec { name: string, n: i64 }
        fn string_slice_from(s: string, start: i64) -> string { return s }
        fn pick(a: string, b: string, c: i64) -> i64 {
            let x = if c == 1 { a } else { b }
            let y = if c == 1 { b } else { a }
            if x == y { return 1 }
            return 0
        }
        fn tails(a: string, b: string) -> i64 {
            if a.slice_from(0) == b.slice_from(0) { return 1 }
            return 0
        }
        fn same_first(ds: [Dec; 2]) -> i64 {
            if ds[0].name == ds[1].name { return 1 }
            if ds[0].n == ds[1].n { return 2 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    // The method means the function of std: the one of the file is named in a warning.
    let kinds: Vec<RefusedKind> = analysis
        .refused
        .iter()
        .filter(|r| !super::warns_of_a_text(r))
        .map(|r| r.kind)
        .collect();
    assert_eq!(
        kinds,
        vec![RefusedKind::Said(crate::diagnostics::NARROWING_CODE); 2]
    );
    let rewritten = analysis.rewritten.expect("three string comparisons");
    assert_eq!(string_eq_calls(&rewritten), 3);
}

/// Two operands of unknown type may both be strings: refused, not compiled to
/// a handle compare. An operand of known non-string type keeps the other an
/// integer comparison.
#[test]
fn two_operands_of_unknown_type_are_refused() {
    let module = crate::parser::parse(
        r#"fn mystery() -> i64 { return 0 }
        fn generic_eq<T>(a: T, b: T) -> i64 {
            if a == b { return 1 }
            return 0
        }
        fn control(n: i64) -> i64 {
            let u = undeclared()
            let v = undeclared()
            if u == v { return 1 }
            if u == n { return 2 }
            if u == 0 { return 3 }
            if mystery() == mystery() { return 4 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.rewritten.is_none());
    let kinds: Vec<RefusedKind> = analysis
        .refused
        .iter()
        .filter(|r| !super::warns_of_a_text(r))
        .map(|r| r.kind)
        .collect();
    assert_eq!(kinds, vec![RefusedKind::Untyped, RefusedKind::Untyped]);
    let message = refusal_message(&analysis.refused[0]);
    assert!(message.contains("string_eq"), "{message}");
}

/// Enum payload bindings take the variant's declared payload type; a match
/// whose every arm is a string is a string.
#[test]
fn match_payloads_and_match_values_are_typed() {
    let module = crate::parser::parse(
        r#"enum Tok { Word(string), Num(i64) }
        fn same_word(a: Tok, b: string) -> i64 {
            match a {
                Tok::Word(w) => { if w == b { return 1 } return 0 },
                Tok::Num(n) => { if n == 3 { return 2 } return 0 },
            }
        }
        fn label(a: Tok) -> i64 {
            let text = match a {
                Tok::Word(w) => w,
                Tok::Num(_) => "number",
            }
            if text == "number" { return 1 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.refused.is_empty());
    let rewritten = analysis.rewritten.expect("two string comparisons");
    assert_eq!(string_eq_calls(&rewritten), 2);
}

/// A reassigned record binding stays a record when every assignment keeps it
/// one, so its string field still compares by bytes; a binding that is a
/// string on one path and an integer on another is not a string.
#[test]
fn reassignment_keeps_a_fact_only_when_every_value_keeps_it() {
    let module = crate::parser::parse(
        r#"struct Node { name: string, next: Node }
        fn walk(head: Node, flag: i64) -> i64 {
            let mut cur = head
            cur = cur.next
            if cur.name == "x" { return 1 }
            let mut mixed = "a"
            if flag == 1 { mixed = 5 }
            if mixed == "a" { return 2 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    let kinds: Vec<RefusedKind> = analysis
        .refused
        .iter()
        .filter(|r| !super::warns_of_a_text(r))
        .map(|r| r.kind)
        .collect();
    assert_eq!(kinds, vec![RefusedKind::Mixed]);
    let rewritten = analysis.rewritten.expect("the record field comparison");
    assert_eq!(string_eq_calls(&rewritten), 1);
}

/// Numeric code of every shape stays an integer comparison with no refusal:
/// loop counters, intrinsic and arithmetic results, enum values, collection
/// lengths, tuple positions and `as` casts.
#[test]
fn typed_numeric_comparisons_are_untouched() {
    let module = crate::parser::parse(
        r#"enum Mode { On, Off }
        const LIMIT = 4
        fn control(xs: array<i64>, m: Mode, p: (i64, string)) -> i64 {
            for i in 0..3 {
                if i == LIMIT { return 1 }
                if xs[i] == xs.len() { return 2 }
            }
            for x in xs { if x == xs[0] { return 3 } }
            if __mind_load_i64(0) == 1 + 2 { return 4 }
            if m == Mode::Off { return 5 }
            if p.0 == (p.0 as i64) { return 6 }
            if p.1 == "x" { return 7 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.refused.is_empty());
    let rewritten = analysis.rewritten.expect("the tuple string position");
    assert_eq!(string_eq_calls(&rewritten), 1);
}

fn refused_kinds(analysis: &Analysis) -> Vec<RefusedKind> {
    analysis
        .refused
        .iter()
        .filter(|r| !super::warns_of_a_text(r))
        .map(|r| r.kind)
        .collect()
}

/// Two results of functions with no `->` compared as handles, and a result may have no value.
#[test]
fn results_of_functions_without_a_result_type_are_not_unit() {
    let module = crate::parser::parse(
        r#"struct Box { v: i64 }
        fn mk() { return "abc" }
        fn tail() { "abc" }
        fn box_name(b: Box) { return "abc" }
        fn nothing(x: i64) { let y = x }
        fn control(b: Box) -> i64 {
            if mk() == mk() { return 1 }
            let a = mk()
            let c = mk()
            if a == c { return 2 }
            if b.name() == b.name() { return 3 }
            if tail() == tail() { return 4 }
            if nothing(1) == nothing(2) { return 5 }
            return 0
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.rewritten.is_none());
    let kinds = refused_kinds(&analysis);
    assert_eq!(kinds[..4], [RefusedKind::Untyped; 4]);
    assert_eq!(kinds[4..], [RefusedKind::NoValue("==")]);
}

/// A string given to an `i64` parameter, returned through an `i64` result
/// (by `return` or as the tail), stored in an `i64` field (by a literal or an
/// assignment), an `i64` variant payload or an `[i64; N]` binding is still a
/// string handle; so is a value read back out of such a slot and returned
/// again. Each comparison of two of them was an integer comparison.
#[test]
fn strings_stored_where_another_type_is_declared_are_not_trusted() {
    let module = crate::parser::parse(
        r#"struct Box { v: i64 }
        struct Cell { v: i64 }
        enum Tok { Num(i64), End }
        fn eqh(a: i64, b: i64) -> i64 {
            if a == b { return 1 }
            return 0
        }
        fn mk() -> i64 { return "abc" }
        fn tail() -> i64 { "abc" }
        fn num(t: Tok) -> i64 {
            match t {
                Tok::Num(n) => n,
                Tok::End => 0,
            }
        }
        fn probes(c: Cell, d: Cell) -> i64 {
            let r = eqh("abc", "abc")
            if mk() == mk() { return 1 }
            if tail() == tail() { return 2 }
            let a = Box { v: "abc" }
            let b = Box { v: "abc" }
            if a.v == b.v { return 3 }
            if num(Tok::Num("abc")) == num(Tok::Num("abc")) { return 4 }
            let xs: [i64; 2] = ["abc", "abc"]
            if xs[0] == xs[1] { return 5 }
            c.v = "abc"
            if c.v == d.v { return 6 }
            return r
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.rewritten.is_none());
    assert_eq!(refused_kinds(&analysis), vec![RefusedKind::Untyped; 7]);
}

/// Positive control: the same slots given integers keep their declared
/// type, so every comparison stays an integer comparison with no refusal.
#[test]
fn integer_slots_given_integers_stay_integer_comparisons() {
    let module = crate::parser::parse(
        r#"struct Box { v: i64 }
        enum Tok { Num(i64), End }
        fn eqh(a: i64, b: i64) -> i64 {
            if a == b { return 1 }
            return 0
        }
        fn mk() -> i64 { return 7 }
        fn tail() -> i64 { 7 }
        fn num(t: Tok) -> i64 {
            match t {
                Tok::Num(n) => n,
                Tok::End => 0,
            }
        }
        fn control(c: Box) -> i64 {
            let r = eqh(1, 2)
            if mk() == tail() { return 1 }
            let a = Box { v: 1 }
            if a.v == c.v { return 2 }
            if num(Tok::Num(1)) == num(Tok::End) { return 3 }
            let xs: [i64; 2] = [1, 2]
            if xs[0] == xs[1] { return 4 }
            c.v = 3
            return r
        }"#,
    )
    .unwrap();
    let analysis = analyze(&module);
    assert!(analysis.refused.is_empty());
    assert!(analysis.rewritten.is_none());
}

/// A long sum of numbers asks for no element type for each of its parts again: the count grows with
/// the square of the terms, as one question for each operator reads the terms in front of it.
// Mutant: `table_result` asks `two_types` before it knows that both sides are tables.
#[test]
fn a_long_sum_of_numbers_asks_little_for_element_types() {
    let asked = |(head, term): (&str, &str), terms: usize| {
        let sum = vec![term; terms].join(" + ");
        let source = format!("struct P {{ a: i64 }}\n{head} return {sum}; }}");
        let module = crate::parser::parse(&source).expect("the sum");
        super::tables::ASKED.with(|asked| asked.set(0));
        assert!(analyze(&module).refused.is_empty(), "{term}");
        super::tables::ASKED.with(|asked| asked.get())
    };
    let cells = "fn f() -> i64 { let a = [1, 2, 3, 4];";
    let shapes = [
        ("fn f(x: i64) -> i64 {", "x"),
        ("fn f(p: P) -> i64 {", "p.a"),
        (cells, "a.len()"),
        (cells, "a[1]"),
    ];
    let mut grows = Vec::new();
    for shape in shapes {
        let mut last = asked(shape, 50);
        assert!(last > 0, "the control: {}", shape.1);
        for terms in [100, 200] {
            let count = asked(shape, terms);
            println!("{} x {terms}: {count}", shape.1);
            if count > 5 * last || count > 4 * terms * terms {
                grows.push((shape.1, terms, last, count));
                break;
            }
            last = count;
        }
    }
    assert!(grows.is_empty(), "{grows:?}");
}

/// A call asks the module table for the file of its function only where the name is one that std
/// answers with 1 or 0. A program of many calls asked for each of them, 12 times for a line.
// Mutant: `answer` asks `is_of_program` before it looks into the list.
#[cfg(feature = "cross-module-imports")]
#[test]
fn a_call_asks_the_module_table_for_a_predicate_of_std_alone() {
    let asked = |callee: &str, lines: usize| {
        let line = format!("s = s + {callee}(s);\n");
        let source = format!(
            "fn f(a: i64) -> i64 {{ return a + 1; }}\n\
             fn main() -> i64 {{\nlet mut s: i64 = 0;\n{}return s;\n}}",
            line.repeat(lines)
        );
        let module = crate::parser::parse(&source).expect("the calls");
        super::truths::ASKED.with(|asked| asked.set(0));
        analyze(&module);
        super::truths::ASKED.with(|asked| asked.get())
    };
    assert!(asked("is_dir", 3) > 0, "the control");
    assert_eq!([1, 50].map(|lines| asked("f", lines)), [0, 0]);
}
