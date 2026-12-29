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
