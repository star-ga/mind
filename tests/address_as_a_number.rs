// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A text, a record, a tuple, an enum value with parts or a container that stands where a number
//! is written is E2001 at the value when it is a literal that comes, on the straight line of
//! `main`, to a `print` or to the result, and a warning there on any other way. A program that only keeps the address
//! and gives it back to a function that reads it is accepted.
#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

mod common;
use std::process::Command;

fn check(name: &str, source: &str) -> (Option<i32>, String) {
    let path = common::scratch_dir("address_as_a_number").join(format!("{name}.mind"));
    std::fs::write(&path, source).expect("write the program");
    let out = Command::new(common::require_mindc())
        .args(["check", "--no-fmt", "--no-lint"])
        .arg(&path)
        .output()
        .expect("start mindc check");
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    (out.status.code(), text.into_owned())
}

/// Name, program, and the text whose last place in the program is the refused value.
const REFUSED: &[(&str, &str, &str)] = &[
    (
        "let",
        "fn main() -> i64 { let n: i64 = \"12\"; return n % 100; }",
        "\"12\"",
    ),
    (
        "result",
        "fn f() -> i64 { return \"a\"; } fn main() -> i64 { return f() % 100; }",
        "\"a\"",
    ),
    (
        "tail",
        "fn f() -> i64 { \"a\" } fn main() -> i64 { return f() % 100; }",
        "\"a\"",
    ),
    (
        "argument",
        "fn g(n: i64) -> i64 { return n % 100; } fn main() -> i64 { return g(\"12\"); }",
        "\"12\"",
    ),
    (
        "const",
        "const N: i64 = \"12\"; fn main() -> i64 { return N % 100; }",
        "\"12\"",
    ),
    (
        "assignment",
        "fn main() -> i64 { let mut n: i64 = 0; n = \"12\"; return n % 100; }",
        "\"12\"",
    ),
    (
        "assignment_no_type",
        "fn main() -> i64 { let mut n = 0; n = \"12\"; return n % 100; }",
        "\"12\"",
    ),
    (
        "first_of_three_ways",
        "fn main() -> i64 { let k = 1; let mut n: i64 = 0; match k { 1 => { n = \"a\"; }, 2 => { n = \"b\"; }, _ => { n = \"c\"; } } return n % 100; }",
        "\"a\"",
    ),
    (
        "last_change_of_a_way",
        "fn main() -> i64 { let k = 1; let mut n: i64 = 0; if k == 1 { n = 3; n = \"a\"; } else { n = 4; n = \"b\"; } return n % 100; }",
        "\"a\"",
    ),
    (
        "field",
        "struct B { v: i64 } fn main() -> i64 { let b = B { v: \"12\" }; return b.v % 100; }",
        "\"12\"",
    ),
    (
        "field_assignment",
        "struct B { v: i64 } fn main() -> i64 { let mut b = B { v: 1 }; b.v = \"12\"; return b.v % 100; }",
        "\"12\"",
    ),
    (
        "record",
        "struct P { a: i64 } fn main() -> i64 { let n: i64 = P { a: 1 }; return n % 100; }",
        "P { a: 1 }",
    ),
    (
        "tuple",
        "fn main() -> i64 { let n: i64 = (1, 2); return n % 100; }",
        "(1, 2)",
    ),
    (
        "variant",
        "enum S { A, B(i64), } fn main() -> i64 { let n: i64 = S::B(1); return n % 100; }",
        "S::B(1)",
    ),
    (
        "option",
        "fn main() -> i64 { let n: i64 = Some(5); return n % 100; }",
        "Some(5)",
    ),
    (
        "vec",
        "fn main() -> i64 { let v: Vec<i64> = vec_new(); let n: i64 = v; return n % 100; }",
        "v; return n",
    ),
    (
        "map",
        "fn main() -> i64 { let m: Map<i64, i64> = map_new(); let n: i64 = m; return n % 100; }",
        "m; return n",
    ),
    (
        "text_parameter",
        "fn f(s: String) -> i64 { let n: i64 = s; return n % 100; } fn main() -> i64 { return f(\"1\"); }",
        "s; return n",
    ),
    (
        "text_field",
        "struct P { name: String } fn main() -> i64 { let p = P { name: \"ab\" }; let n: i64 = p.name; return n % 100; }",
        "p.name",
    ),
    (
        "if_value",
        "fn main() -> i64 { let c = true; let n: i64 = if c { \"12\" } else { \"3\" }; return n % 100; }",
        "\"12\"",
    ),
    (
        "match_value",
        "fn main() -> i64 { let k = 1; let n: i64 = match k { 1 => \"12\", _ => \"3\" }; return n % 100; }",
        "\"12\"",
    ),
    (
        "block_value",
        "fn main() -> i64 { let n: i64 = { let z = 1; \"12\" }; return n % 100; }",
        "\"12\"",
    ),
    (
        "parentheses",
        "fn main() -> i64 { let n: i64 = ((\"12\")); return n % 100; }",
        "((\"12\"))",
    ),
    (
        "closure",
        "fn main() -> i64 { let k = 1; let f = |k; x: i64| -> i64 { let n: i64 = \"12\"; n % 100 + x + k }; return f(1); }",
        "\"12\"",
    ),
    (
        "method_argument",
        "struct P { a: i64 }\ntrait T { fn m(self, n: i64) -> i64 }\nimpl T for P { fn m(self, n: i64) -> i64 { return n % 100 + self.a; } }\nfn main() -> i64 { let p = P { a: 1 }; return p.m(\"12\"); }",
        "\"12\"",
    ),
    (
        "through_a_function",
        "fn id(x: i64) -> i64 { return x; } fn main() -> i64 { let n: i64 = id(\"12\"); return n % 100; }",
        "\"12\"",
    ),
    (
        "loop_in_the_callee",
        "fn sum(n: i64) -> i64 { let mut k: i64 = n; let mut s: i64 = 0; while k > 0 { s = s + k % 10; k = k / 10; } return s; } fn main() -> i64 { return sum(\"12\"); }",
        "\"12\"",
    ),
    (
        "bool",
        "fn main() -> i64 { let b: bool = \"x\"; let k: i64 = b as i64; return k % 100; }",
        "\"x\"",
    ),
    (
        "assignment_in_a_script",
        "let mut n = 0;\nn = \"12\";\nn % 100",
        "\"12\"",
    ),
    (
        "statement_of_a_script",
        "fn g(n: i64) -> i64 { return n % 100; }\ng(\"12\")",
        "\"12\"",
    ),
    (
        "divisor",
        "fn main() -> i64 { let n: i64 = \"12\"; return 1000 / n; }",
        "\"12\"",
    ),
    (
        "product",
        "fn main() -> i64 { let n: i64 = \"12\"; return n * 3; }",
        "\"12\"",
    ),
    (
        "result_of_main",
        "fn main() -> i64 { return \"a\"; }",
        "\"a\"",
    ),
    (
        "sum_as_result_of_main",
        "fn main() -> i64 { let n: i64 = \"12\"; let k: i64 = n + 1; return k; }",
        "\"12\"",
    ),
    (
        "number_for_a_text",
        "fn main() -> i64 { let s: String = 5; return s.len(); }",
        "5",
    ),
    (
        "number_for_a_text_parameter",
        "fn f(s: String) -> i64 { return s.len(); } fn main() -> i64 { return f(5); }",
        "5",
    ),
];

/// The rows of `REFUSED` whose value does not come to its use on the straight line of `main`,
/// or comes to it behind `/` or `%`.
const WARNED: &[&str] = &[
    "let",
    "record",
    "parentheses",
    "divisor",
    "result",
    "tail",
    "argument",
    "const",
    "assignment",
    "assignment_no_type",
    "first_of_three_ways",
    "last_change_of_a_way",
    "field",
    "field_assignment",
    "vec",
    "map",
    "text_parameter",
    "text_field",
    "if_value",
    "match_value",
    "block_value",
    "closure",
    "method_argument",
    "through_a_function",
    "loop_in_the_callee",
    "assignment_in_a_script",
    "statement_of_a_script",
];

/// Right programs: the address is read, compared with 0 or never used, or the name is a number.
const ACCEPTED: &[(&str, &str)] = &[
    (
        "text_to_std",
        "fn main() -> i64 { let s: i64 = \"abc\"; return string_len(s); }",
    ),
    (
        "argument_to_std",
        "fn n(s: i64) -> i64 { return string_len(s); } fn main() -> i64 { return n(\"abcd\"); }",
    ),
    (
        "result_to_std",
        "fn mk() -> i64 { return \"abc\"; } fn main() -> i64 { return string_len(mk()) * 2; }",
    ),
    (
        "field_to_std",
        "struct B { h: i64 } fn main() -> i64 { let b = B { h: \"abc\" }; return string_len(b.h); }",
    ),
    (
        "raw_read",
        "fn at(s: i64) -> i64 { return s + 8; } fn main() -> i64 { let h: i64 = \"abcd\"; return __mind_load_i64(at(h)); }",
    ),
    (
        "null_test",
        "fn main() -> i64 { let h: i64 = \"abc\"; if h == 0 { return 1; } return 2; }",
    ),
    (
        "not_read",
        "fn main() -> i64 { let a: i64 = \"x\"; let _ = a; return 3; }",
    ),
    (
        "offset",
        "fn main() -> i64 { let a: i64 = \"x\"; let b: i64 = a + 16; return (b - a) / 8; }",
    ),
    (
        "record_and_back",
        "struct P { a: i64 } fn main() -> i64 { let h: i64 = P { a: 5 }; let p: P = h; return p.a % 3; }",
    ),
    (
        "text_or_number",
        "fn size(v: i64, text: bool) -> i64 { if text { return string_len(v); } return v % 100; } fn main() -> i64 { return size(\"abc\", true) + size(207, false); }",
    ),
    (
        "number_on_one_path",
        "fn f(c: bool) -> i64 { if c { return 5; } return \"a\"; } fn main() -> i64 { return f(true) % 100; }",
    ),
    (
        "new_value",
        "fn main() -> i64 { let mut n: i64 = \"12\"; n = 7; return n % 100; }",
    ),
    (
        "new_value_in_a_branch",
        "fn main() -> i64 { let c = true; let mut n: i64 = \"12\"; if c { n = 7; } return n % 100; }",
    ),
    (
        "new_value_in_a_loop",
        "fn main() -> i64 { let mut n: i64 = \"a\"; while true { n = 5; break; } return n % 100; }",
    ),
    (
        "new_value_by_another_name",
        "struct B { v: i64 } fn main() -> i64 { let b = B { v: \"12\" }; let c = b; c.v = 5; return b.v % 100; }",
    ),
    (
        "new_value_by_a_function",
        "struct P { a: i64 } fn set(p: P) -> i64 { p.a = 6; return 0; } fn main() -> i64 { let p = P { a: \"x\" }; let u = set(p); return p.a % 100 + u; }",
    ),
    (
        "inner_name",
        "fn main() -> i64 { let n: i64 = \"12\"; let k = string_len(n); if k > 0 { let n: i64 = 9; return n % 100; } return 1; }",
    ),
    (
        "name_in_a_pattern",
        "enum S { A, B(i64), } fn main() -> i64 { let n: i64 = \"x\"; let s = S::B(12); return match s { S::A => 1, S::B(n) => n % 100, }; }",
    ),
    (
        "endless_loop",
        "fn f() -> i64 { loop { return 1; } } fn main() -> i64 { return f(); }",
    ),
    (
        "unit_result",
        "fn g() -> i64 { return \"a\"; } fn f() -> unit { g(); } fn main() -> i64 { f(); return 3; }",
    ),
    (
        "captured_bool",
        "fn main() -> i64 { let n: bool = true; let f = |n; x: i64| -> i64 { if n { x } else { 0 } }; return f(3); }",
    ),
    (
        "captured_text",
        "fn main() -> i64 { let s = \"abc\"; let f = |s; x: i64| -> i64 { string_len(s) * x }; return f(2); }",
    ),
    (
        "type_parameter",
        "fn id<T>(x: T) -> T { return x; } fn main() -> i64 { let n: i64 = id(12); return n % 100; }",
    ),
    (
        "bool_as_number",
        "fn main() -> i64 { let n: i64 = true; return n % 100; }",
    ),
    (
        "plain_variant",
        "enum E { A, B, } fn main() -> i64 { let n: i64 = E::B; return n % 100; }",
    ),
    (
        "null_record",
        "struct P { a: i64 } fn mk(c: bool) -> P { if c { return P { a: 4 }; } return 0; } fn main() -> i64 { let p = mk(true); return p.a; }",
    ),
    (
        "number_not_read",
        "fn f(s: String) -> i64 { return 3; } fn main() -> i64 { return f(5); }",
    ),
    (
        "own_function",
        "fn text() -> i64 { return 4; } fn main() -> i64 { let n: i64 = text(); return n % 100; }",
    ),
];

/// `line:column` of the last place of `value` in `source`.
fn place_of(source: &str, value: &str) -> String {
    let at = source
        .rfind(value)
        .expect("the value stands in the program");
    let line = source[..at].matches('\n').count() + 1;
    let start = source[..at].rfind('\n').map_or(0, |end| end + 1);
    format!(":{line}:{}:", at - start + 1)
}

#[test]
fn an_address_that_the_program_computes_with_is_reported_at_the_value() {
    for (name, source, value) in REFUSED {
        let (status, text) = check(name, source);
        let place = place_of(source, value);
        let warned = WARNED.contains(name);
        assert_eq!(status, Some(i32::from(!warned)), "{name}: {text}");
        let errors = usize::from(!warned);
        assert_eq!(text.matches("E2001").count(), errors, "{name}: {text}");
        assert!(!warned || text.contains("value_change"), "{name}: {text}");
        assert!(text.contains(&place), "{name}, wanted {place}: {text}");
    }
}

#[test]
fn a_number_for_a_record_parameter_that_is_read_is_e2026_at_the_number() {
    let source =
        "struct P { a: i64 } fn g(p: P) -> i64 { return p.a; } fn main() -> i64 { return g(5); }";
    let (status, text) = check("number_for_a_record", source);
    assert_eq!(status, Some(1), "{text}");
    assert_eq!(text.matches("E2026").count(), 1, "{text}");
    assert!(text.contains(&place_of(source, "5")), "{text}");
}

#[test]
fn an_address_that_stays_an_address_is_accepted() {
    for (name, source) in ACCEPTED {
        let (status, text) = check(name, source);
        assert_eq!(status, Some(0), "{name}: {text}");
    }
}
