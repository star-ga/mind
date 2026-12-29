// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Records in the lane (`records.rs`): with the mark of the compiler and without it.

use super::*;

const PAIR: &str = "struct Pair { a: i64, f: f64, v: array<i64> }\n";

/// Records that share the names of their fields, with other types.
const MANY: &str = "struct A { x: i64 }\nstruct B { x: i64, y: i64 }\nstruct F { x: f64, n: i64 }\n\
    struct G { ok: bool, n: i64 }\nstruct L { v: array<i64>, en: array<A> }\n\
    struct N { a: A, b: B }\n";

/// The refusal of `source` below the records `above`, `""` when the lane takes it.
fn below(above: &str, source: &str, marked: bool) -> &'static str {
    let ast = crate::parser::parse(&format!("{above}{source}")).expect(source);
    let seed = LaneSeed::new(&[], &[]).with_records(marked);
    let verdict = profile_lane_admits_source_seeded(&ast, &seed, true);
    verdict.map_or_else(|refusal| refusal.construct, |()| "")
}

fn verdict(source: &str, marked: bool) -> &'static str {
    below(PAIR, source, marked)
}

/// The refusal of the statements `line` between one name of each record of [`MANY`].
fn line(line: &str) -> &'static str {
    let source = format!(
        "fn first(b: B) -> i64 {{ return b.y; }}\nfn number(n: i64) -> i64 {{ return n; }}\n\
         fn both(l: array<B>) -> i64 {{ return l.len(); }}\n\
         fn f(a: A, b: B, g: G, n: N, k: i64) -> i64 {{\n\
         let mut m = A {{ x: 1 }}; let mut l: array<A> = [a, m]; let mut w: array<i64> = [1];\n\
         let q = F {{ x: 0.5, n: 2 }}; {line} return 0; }}\n\
         fn main() -> i64 {{ return 0; }}"
    );
    below(MANY, &source, true)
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

/// The key of a field is its record and its name.
#[test]
fn a_field_name_of_two_records_has_the_type_of_its_own_record() {
    for text in [
        "a.x = q.n + a.x; q.x = q.x + 0.25; let i: i64 = a.x; let r: f64 = q.x;",
        "l[0].x = 4; let i: i64 = l[1].x + n.a.x; for e in l { e.x = e.x + 1; }",
        "let i: i64 = first(n.b) + n.b.x; let c = L { v: [1], en: [a] }; c.en.push(m); c.v.push(2);",
    ] {
        assert_eq!(line(text), "", "{text}");
    }
    for text in [
        "q.x = a.x;",
        "a.x = q.x;",
        "let i: i64 = q.x;",
        "let r: f64 = l[0].x;",
        "let r = a.x + q.x;",
        "let c = F { x: a.x, n: 1 };",
        "let c = A { x: q.x };",
    ] {
        assert_eq!(line(text), "lane.type.mismatch", "{text}");
    }
}

#[test]
fn a_place_of_a_record_takes_that_record_only() {
    for text in [
        "m = a; m = n.a; m = l[0]; n.a = m; l[0] = n.a; l.push(m); let c: A = l.pop();",
        "let c: B = n.b; first(c); let d = N { a: m, b: b }; let i = l.get(0).x; l.set(0, a);",
        "let c = if k > 1 { a } else { m }; c.x = 3; let e: array<A> = array<A>.new(); l = e;",
        "for e in [a, m] { m = e; } let e: array<A> = []; e.push(a); let c = L { v: w, en: e };",
    ] {
        assert_eq!(line(text), "", "{text}");
    }
    for text in [
        "m = b;",
        "m = 5;",
        "m = k;",
        "m = \"a\";",
        "let c: B = a;",
        "let c: B = k;",
        "first(a);",
        "first(k);",
        "first(l[0]);",
        "n.a = b;",
        "n.b = a;",
        "n.a = k;",
        "let c = N { a: b, b: b };",
        "let c = N { a: 7, b: b };",
        "l.push(b);",
        "l.push(k);",
        "l[0] = b;",
        "l[0] = 3;",
        "l.set(0, b);",
        "w.push(a);",
        "w[0] = a;",
        "let e: array<A> = [b];",
        "let e: array<A> = [a, 3];",
        "let e: array<i64> = [a];",
        "let e: array<B> = l;",
        "both(l);",
        "l = w;",
        "w = l;",
        "let c = L { v: l, en: l };",
        "let c = L { v: w, en: w };",
    ] {
        assert_eq!(line(text), "lane.type.mismatch", "{text}");
    }
    let two = "let c = if k > 1 { a } else { b };";
    assert_eq!(line(two), "lane.type.branch_mismatch");
}

#[test]
fn a_result_of_a_record_is_that_record() {
    for (body, wanted) in [
        ("return B { x: 1, y: 2 };", ""),
        ("B { x: 1, y: 2 }", ""),
        ("return A { x: 1 };", "lane.type.mismatch"),
        ("A { x: 1 }", "lane.type.mismatch"),
        ("return 5;", "lane.type.mismatch"),
        ("5", "lane.type.mismatch"),
    ] {
        let source = format!("fn f() -> B {{ {body} }}\nfn main() -> i64 {{ return 0; }}");
        assert_eq!(below(MANY, &source, true), wanted, "{body}");
    }
    let number = "fn f(a: A) -> i64 { return a; }\nfn main() -> i64 { return 0; }";
    assert_eq!(below(MANY, number, true), "lane.type.mismatch");
}

#[test]
fn a_record_is_no_number() {
    for (text, wanted) in [
        ("if a { number(1); }", "lane.type.mismatch"),
        ("while a { break; }", "lane.type.mismatch"),
        ("if a && k > 1 { number(1); }", "lane.type.mismatch"),
        ("for i in 0..a { number(i); }", "lane.type.mismatch"),
        ("let c = !a;", "lane.type.mismatch"),
        ("let c = -a;", "lane.source.neg_type"),
        ("let c = a + 8;", "lane.type.mismatch"),
        ("let c = a + m;", "lane.binop.non_scalar"),
        ("let c = a == m;", "lane.binop.non_scalar"),
        ("let c = a == 0;", "lane.type.mismatch"),
        ("let c = a & 7;", "lane.type.mismatch"),
        ("let c = a as i64;", "lane.source.cast"),
        ("let c = k as A;", "lane.source.cast"),
        ("let c: i64 = a;", "lane.type.mismatch"),
        ("number(a);", "lane.type.mismatch"),
        ("a.x = b;", "lane.type.mismatch"),
        ("let c = A { x: b };", "lane.type.mismatch"),
        ("let c = w[a];", "lane.type.mismatch"),
        ("let c = __mind_load_i64(a);", "lane.type.mismatch"),
    ] {
        assert_eq!(line(text), wanted, "{text}");
    }
}

#[test]
fn a_print_takes_no_record() {
    let print = |text: &str| {
        let main = format!(
            "fn main() -> i64 {{ let n = N {{ a: A {{ x: 1 }}, b: B {{ x: 2, y: 3 }} }}; print({text}); 0 }}"
        );
        let ast = crate::parser::parse(&format!("{MANY}{main}")).expect(text);
        let seed = LaneSeed::new(&[], &[]).with_records(true).with_print(true);
        profile_lane_admits_source_seeded(&ast, &seed, true).map_err(|r| (r.construct, r.at))
    };
    assert_eq!(print("n.a.x"), Ok(()));
    for text in ["n", "n.a", "\"a\", n", "[n.a]"] {
        let (key, at) = print(text).unwrap_err();
        let wanted = match text {
            "[n.a]" => "lane.source.array_literal",
            _ => "lane.source.print_argument",
        };
        assert_eq!(key, wanted, "{text}");
        assert!(at.is_some_and(|at| at > MANY.len()), "{text}");
    }
}

#[test]
fn a_literal_has_each_field_of_its_record_one_time() {
    for (text, wanted) in [
        ("let c = B { y: 1, x: 2 };", ""),
        ("let c = B { x: 1 };", "lane.source.struct"),
        ("let c = A { x: 1, y: 2 };", "lane.source.struct"),
        ("let c = A { x: 1, x: 2 };", "lane.source.struct"),
        ("let c = a.y;", "lane.source.struct"),
        ("a.y = 1;", "lane.source.struct"),
        ("let c = k.x;", "lane.source.struct"),
        ("k.x = 1;", "lane.source.struct"),
    ] {
        assert_eq!(line(text), wanted, "{text}");
    }
}

/// The place of a `bool` holds 0 or 1. A truth value in a number field is that number.
#[test]
fn a_bool_field_takes_a_truth_value() {
    for text in [
        "g.ok = k > 1; g.ok = true; g.ok = g.ok; g.ok = !k; g.ok = k > 1 && k < 9;",
        "let c = G { ok: (k == 2), n: 256 }; if c.ok { number(1); } let t: bool = c.ok;",
        "g.ok = if k > 1 { let t: bool = k > 2; t } else { false }; a.x = k > 1; a.x = g.ok;",
        "let t = k > 1; g.ok = t; let c = G { ok: t, n: t + 1 }; if t { let t = 7; number(t); }",
    ] {
        assert_eq!(line(text), "", "{text}");
    }
    for text in [
        "g.ok = k;",
        "g.ok = g.n;",
        "g.ok = 5;",
        "g.ok = k + 1;",
        "g.ok = number(k);",
        "g.ok = if k > 1 { k } else { 0 };",
        "let c = G { ok: k, n: 1 };",
        "g.ok = a;",
        "g.ok = q.x;",
        "let t = k + 1; g.ok = t;",
        "let mut t = k > 1; t = k; g.ok = t;",
        "let t = k > 1; if t { let t = k; g.ok = t; }",
        "let t = k > 1; for t in 0..k { g.ok = t; }",
    ] {
        assert_eq!(line(text), "lane.type.mismatch", "{text}");
    }
}

/// The declaration of a C function names no record, so nothing proves one behind its value.
#[test]
fn a_c_function_gives_and_takes_no_record() {
    let c = "extern \"C\" { fn labs(x: i64) -> i64; }\n";
    let body = |line: &str| {
        let main = format!("fn main() -> i64 {{ let mut a = A {{ x: 1 }}; {line} return 0; }}");
        below(MANY, &format!("{c}{main}"), true)
    };
    assert_eq!(
        body("a.x = labs(a.x); let n = labs(1); let m: i64 = n;"),
        ""
    );
    for text in [
        "a = labs(1);",
        "let n = labs(1); a = n;",
        "let c: A = labs(1);",
        "labs(a);",
        "let l: array<A> = [labs(1)];",
        "let c = N { a: labs(1), b: B { x: 1, y: 1 } };",
        "let c = if a.x > 1 { a } else { labs(1) };",
    ] {
        let key = body(text);
        let keys = ["lane.type.mismatch", "lane.type.branch_mismatch"];
        assert!(keys.contains(&key), "{text}: {key}");
    }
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
