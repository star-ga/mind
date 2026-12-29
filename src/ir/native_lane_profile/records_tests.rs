// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Records in the lane (`records.rs`): with the mark of the compiler and without it.

use super::*;

const PAIR: &str = "struct Pair { a: i64, f: f64, v: array<i64> }\n";

/// The refusal of `source` below the record `Pair`, `""` when the lane takes it.
fn verdict(source: &str, marked: bool) -> &'static str {
    let ast = crate::parser::parse(&format!("{PAIR}{source}")).expect(source);
    let seed = LaneSeed::new(&[], &[]).with_records(marked);
    let verdict = profile_lane_admits_source_seeded(&ast, &seed, true);
    verdict.map_or_else(|refusal| refusal.construct, |()| "")
}

#[test]
fn a_record_needs_a_compiler_that_takes_it() {
    let made = "fn main() -> i64 { let p = Pair { a: 1, f: 2.5, v: [] }; return p.a; }";
    let given = "fn g(p: Pair) -> Pair { p.a = 5; return p; }\nfn main() -> i64 { return 0; }";
    let listed = "fn g(v: array<Pair>) -> i64 { return v[0].a; }\nfn main() -> i64 { return 0; }";
    assert_eq!([made, given, listed].map(|s| verdict(s, true)), [""; 3]);
    let refused = ["lane.source.struct", "lane.type.named", "lane.type.generic"];
    assert_eq!([made, given, listed].map(|s| verdict(s, false)), refused);
}

#[test]
fn a_field_has_its_declared_type() {
    let body = |line: &str| {
        let head = "fn g(p: Pair) -> f64 {";
        format!("{head} {line} return p.f; }}\nfn main() -> i64 {{ return 0; }}")
    };
    let cases = [
        ("p.f = p.f + 0.5; let n = p.v.len(); p.v.push(p.a);", ""),
        ("let x: f64 = p.a;", "lane.type.mismatch"),
        ("p.a = p.f;", "lane.type.mismatch"),
        (
            "let q = Pair { a: 1.5, f: 1.0, v: [] };",
            "lane.type.mismatch",
        ),
        ("let q: Pear = p;", "lane.type.named"),
        ("let q: array<Pear> = [];", "lane.source.array_element"),
    ];
    for (line, wanted) in cases {
        assert_eq!(verdict(&body(line), true), wanted, "{line}");
    }
}

#[test]
fn an_entry_gives_no_record_to_the_process() {
    let entry = "fn main() -> Pair { return Pair { a: 1, f: 2.5, v: [] }; }";
    assert_eq!(verdict(entry, true), "lane.type.named");
}

/// A name that two records give to fields of two types fits each place: the compiler judges it.
#[test]
fn a_name_of_two_records_is_left_to_the_compiler() {
    let source = "struct Other { a: f64 }\nfn g(o: Other, p: Pair) -> f64 { return o.a + p.f; }\n\
                  fn main() -> i64 { return 0; }";
    assert_eq!(verdict(source, true), "");
}

/// `Option` and `Result` (`sums.rs`): the refusal of `source` for a compiler with or without the mark.
fn summed(source: &str, marked: bool) -> &'static str {
    let head = "fn opt(n: i64) -> Option<i64> { if n > 0 { return Some(n); } return None; }\n\
                fn res(n: i64) -> Result<bool, String> { if n > 0 { return Ok(true); } return Err(\"no\"); }\n";
    let ast = crate::parser::parse(&format!("{head}{source}")).expect(source);
    let seed = LaneSeed::new(&[], &[]).with_sums(marked);
    let verdict = profile_lane_admits_source_seeded(&ast, &seed, true);
    verdict.map_or_else(|refusal| refusal.construct, |()| "")
}

#[test]
fn a_sum_needs_a_compiler_that_takes_it() {
    let source = "fn main() -> i64 { return opt(1).unwrap_or(2); }";
    assert_eq!(summed(source, true), "");
    assert_eq!(summed(source, false), "lane.type.generic");
}

#[test]
fn each_form_of_a_sum_has_the_type_of_its_payload() {
    let cases = [
        (
            "let b: bool = res(1).unwrap_or(false); if !b { return 1; }",
            "",
        ),
        (
            "let o: Option<i64> = None; if o.is_none() { return 1; }",
            "",
        ),
        (
            "match opt(1) { Some(x) => { return x; } _ => { return 2; } }",
            "",
        ),
        ("let n: i64 = match opt(1) { None => 0, Some(x) => x };", ""),
        ("let x: f64 = opt(1).unwrap_or(2);", "lane.type.mismatch"),
        ("let x: i64 = opt(1).unwrap_or(1.5);", "lane.type.mismatch"),
        ("if opt(1).is_ok() { return 1; }", "lane.source.method_call"),
        ("let x = opt(1).unwrap();", "lane.source.method_call"),
        (
            "match opt(1) { Ok(x) => { return 1; } _ => { return 2; } }",
            "lane.source.match",
        ),
        (
            "match opt(1) { Some(3) => { return 1; } _ => { return 2; } }",
            "lane.source.match",
        ),
        (
            "match opt(1) { Some(x) if x > 1 => { return 1; } _ => { return 2; } }",
            "lane.source.match",
        ),
        ("let x: f64 = match n { 0 => 0.5, 1 => 1.5, _ => 2.5 };", ""),
        ("match n { 7 => { return 1; } _ => {} }", ""),
        (
            "let x: i64 = match n { 0 => 1, _ => 2.5 };",
            "lane.type.branch_mismatch",
        ),
        (
            "let x: i64 = match n { -1 => 1, _ => 2 };",
            "lane.source.match",
        ),
        (
            "let x: i64 = match n { 1 => 1, k => k };",
            "lane.source.match",
        ),
        (
            "let x: i64 = match n { 1 if n > 0 => 1, _ => 2 };",
            "lane.source.match",
        ),
        (
            "let x: i64 = match n { 1 => 1, _ => 2, 3 => 3 };",
            "lane.source.match",
        ),
        (
            "match n { 1 => { return 1; } 2 => {} }",
            "lane.source.match",
        ),
        (
            "let x: i64 = match 1.5 { 1 => 1, _ => 2 };",
            "lane.source.match",
        ),
        (
            "let x: i64 = match opt(1) { 1 => 1, _ => 2 };",
            "lane.source.match",
        ),
        ("let o: Option<i64> = res(1);", "lane.type.mismatch"),
        (
            "let o: Option<Option<i64>> = None;",
            "lane.source.sum_payload",
        ),
        ("let o: Option<i32> = None;", "lane.type.int_width"),
        ("let o = Some(3);", "lane.source.binding_type"),
        ("let n: i64 = opt(1);", "lane.type.mismatch"),
    ];
    for (line, wanted) in cases {
        let source = format!("fn main() -> i64 {{ let n = 7; {line} return 0; }}");
        assert_eq!(summed(&source, true), wanted, "{line}");
    }
}

#[test]
fn a_question_mark_leaves_a_function_of_the_same_error() {
    let main = "fn main() -> i64 { return 0; }";
    let cases = [
        ("fn f() -> Option<bool> { return Some(opt(1)? > 2); }", ""),
        (
            "fn f() -> Result<i64, String> { if res(1)? { return Ok(1); } return Ok(2); }",
            "",
        ),
        (
            "fn f() -> Result<i64, f64> { if res(1)? { return Ok(1); } return Ok(2); }",
            "lane.type.mismatch",
        ),
        (
            "fn f() -> Option<i64> { if res(1)? { return Some(1); } return None; }",
            "lane.type.mismatch",
        ),
    ];
    for (function, wanted) in cases {
        assert_eq!(
            summed(&format!("{function}\n{main}"), true),
            wanted,
            "{function}"
        );
    }
}

/// A program with one of the names of its own keeps the refusal, and the entry gives no sum.
#[test]
fn an_own_name_and_an_entry_keep_the_refusal() {
    let used = "fn main() -> i64 { return opt(1).unwrap_or(2); }";
    for own in [
        "enum Result { A, B }",
        "enum E { Some(i64), No }",
        "struct Ok { a: i64 }",
    ] {
        assert_eq!(
            summed(&format!("{own}\n{used}"), true),
            "lane.type.generic",
            "{own}"
        );
    }
    let entry = "fn main() -> Option<i64> { return None; }";
    assert_eq!(summed(entry, true), "lane.type.generic");
}
