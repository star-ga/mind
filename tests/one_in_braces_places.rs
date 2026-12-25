// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `{ a }` at a field or a method of a value: the record of this file answers for its own value
//! only. A record of another file can have a field or a method of the same name, so the braces
//! are refused there; a number went to its set before, without a message.
//! `tests/one_in_braces_run.rs` holds the values.
//!
//! Gate: `cargo test --test one_in_braces_places`

use libmind::parser::parse_with_diagnostics;

#[cfg(feature = "std-surface")]
const ITEMS: &str = "struct P { x: i64, n: i64 }
struct Bag { s: set<i64>, k: i64 }
struct Deep { items: array<i64>, inner: P }
fn deep() -> Deep { return Deep { items: [1], inner: P { x: 1, n: 2 } }; }
trait Put { fn take(self, v: i64) -> i64; fn push(self, v: i64) -> i64; }
impl Put for P {
    fn take(self, v: i64) -> i64 { return v; }
    fn push(self, v: i64) -> i64 { return v; }
}
trait Hold { fn hold(self, v: set<i64>) -> i64; fn take(self, v: set<i64>) -> i64; }
impl Hold for Bag {
    fn hold(self, v: set<i64>) -> i64 { return 7; }
    fn take(self, v: set<i64>) -> i64 { return 7; }
}
enum E { S(i64), N(i64) }
enum F { S(set<i64>), M(i64) }
type Again = F;
";

/// The number of sets in `main`, or the codes of the refusals.
#[cfg(feature = "std-surface")]
fn sets(body: &str) -> Result<usize, Vec<String>> {
    let source = format!("{ITEMS}fn main() -> i64 {{\n    {body}\n}}\n");
    match parse_with_diagnostics(&source) {
        Ok(module) => {
            let main = module.items.last().expect("main");
            Ok(format!("{main:?}").matches("SetLit").count())
        }
        Err(found) => Err(found.iter().map(|one| one.code.to_string()).collect()),
    }
}

#[cfg(feature = "std-surface")]
#[test]
fn the_record_of_the_file_answers_for_its_own_value() {
    for (body, want) in [
        ("let p = P { x: 1, n: 2 }; return p.take({ 5 });", 0),
        ("let mut p = P { x: 1, n: 2 }; p.n = { 5 }; return p.n;", 0),
        ("let b = Bag { s: { 5 }, k: 1 }; return b.hold({ 6 });", 2),
        (
            "let mut b = Bag { s: { 5 }, k: 1 }; b.s = { 6 }; return 1;",
            2,
        ),
        ("let mut d = deep(); d.inner.n = { 5 }; return 1;", 0),
        ("let mut d = deep(); d.items.push({ 5 }); return 1;", 0),
        ("let b = Bag { s: { 5 }, k: 1 }; return b.take({ 6 });", 2),
        // The enum in front of the variant decides, also through an alias.
        ("let e = E::S({ 5 }); return 1;", 0),
        ("let f = F::S({ 5 }); return 1;", 1),
        ("let s = { 5 }; let f = Again::S(s); return 1;", 1),
        // A list has a `push` of the language, also beside a method of the file.
        (
            "let mut xs: array<set<i64>> = []; xs.push({ 5 }); return 1;",
            1,
        ),
        (
            "let mut xs: array<i64> = []; xs.push({ 5 }); return xs[0];",
            0,
        ),
        // A key of a map and an element of a set have the written type.
        (
            "let mut m: map<set<i64>, i64> = {}; m.insert({ 5 }, 4); return 1;",
            1,
        ),
        (
            "let s = { 5 }; let m: map<set<i64>, i64> = { s: 4 }; return 1;",
            1,
        ),
        (
            "let a = { 5 }; let m: map<i64, i64> = { a: 4 }; return 1;",
            0,
        ),
        (
            "let mut m: map<i64, i64> = {}; m.insert({ 5 }, 4); return m.get({ 5 });",
            0,
        ),
        (
            "let t: set<i64> = { 5, 6 }; if t.contains({ 5 }) { return 1; } return 0;",
            1,
        ),
    ] {
        assert_eq!(sets(body), Ok(want), "{body}");
    }
}

/// A closure reads the constant without a capture of it.
#[test]
fn a_constant_that_only_a_closure_reads_is_a_set() {
    let source = "const S = { 5 };\nfn has(s: set<i64>) -> i64 { return 7; }\n\
        fn main() -> i64 {\n    let k = 1;\n    \
        let f = |k; n: i64| -> i64 { return has(S) + n + k; };\n    return f(1);\n}\n";
    let module = parse_with_diagnostics(source).expect("the closure tells what the constant is");
    assert!(format!("{:?}", module.items[0]).contains("SetLit"));
}

#[cfg(feature = "std-surface")]
#[test]
fn a_value_of_another_file_is_not_judged_by_the_record_of_this_one() {
    for body in [
        "let q = elsewhere(1); return q.take({ 5 });",
        "let q = elsewhere(1); let s = { 5 }; return q.take(s);",
        "let mut q = elsewhere(1); q.n = { 5 }; return 1;",
        "let mut q = elsewhere(1); let s = { 5 }; q.n = s; return 1;",
        "let q = Other { n: { 5 }, j: 1 }; return 1;",
        // A set in the record of this file says as little.
        "let q = elsewhere(1); return q.hold({ 5 });",
        "let mut q = elsewhere(1); q.s = { 5 }; return 1;",
        // `bag_get(b, s)` can be the function of the call.
        "let q = elsewhere(1); let s = { 5 }; return q.get(s);",
        "let b = Bag { s: { 5, }, k: 1 }; let s = { 5 }; return b.get(s);",
        // A type of another module says nothing here.
        "let s = { 5 }; let t: other.Pair = (s, 9); return 1;",
        "let t: Pair = ({ 5 }, 9); return 1;",
        "let s = { 5 }; let m = { s: 4 }; return 1;",
        // The same one field further down.
        "let mut q = elsewhere(1); q.items.push({ 5 }); return 1;",
        "let mut q = elsewhere(1); q.items[0] = { 5 }; return 1;",
        "let mut q = elsewhere(1); q.inner.n = { 5 }; return 1;",
    ] {
        assert_eq!(sets(body), Err(vec!["E1001".to_string()]), "{body}");
    }
}

/// The number stands where an older release had a set, so the check says it. A set, a branch and
/// a block with a statement have no warning.
#[cfg(feature = "std-surface")]
#[test]
fn braces_that_are_a_number_are_named() {
    use libmind::type_checker::{TypeEnv, check_module_types_in_file};
    for (body, want) in [
        ("let s = { 5 }; return size(s);", 1),
        ("return size({ 5 });", 1),
        ("let a = { deep().items[0] }; return a;", 1),
        // The written type says that it is the number.
        ("let a: i64 = { deep().items[0] }; return a;", 0),
        ("let s = { 5, }; return Bag { s: s, k: 1 }.k;", 0),
        ("let s = { 5 }; let b = Bag { s: s, k: 1 }; return b.k;", 0),
        (
            "let z = 2; let a = { if z > 1 { 5 } else { 6 } }; return a;",
            0,
        ),
        ("let a = { let b = 5; b }; return a;", 0),
        ("return size(5);", 0),
    ] {
        let source = format!(
            "{ITEMS}fn size(h: i64) -> i64 {{ return h; }}\nfn main() -> i64 {{\n    {body}\n}}\n"
        );
        let module = parse_with_diagnostics(&source).expect(body);
        let found = check_module_types_in_file(&module, &source, None, &TypeEnv::default());
        let named = found.iter().filter(|one| one.code == "one_value");
        assert_eq!(named.count(), want, "{body}");
    }
}

/// `println(s)` can be the `println` of an imported module.
#[cfg(feature = "std-surface")]
#[test]
fn braces_printed_beside_an_import_are_refused() {
    let read = |import: &str, body: &str| {
        parse_with_diagnostics(&format!("{import}fn main() -> i64 {{ {body} }}\n"))
    };
    let plain = "let s = { 5 }; println(s); return 0;";
    assert!(read("", plain).is_ok());
    assert!(read("import std.math;\n", plain).is_ok());
    for body in [
        plain,
        "let s = { 5 }; return other.println(s);",
        "return other.print({ 5 });",
    ] {
        let found = read("import other;\n", body).expect_err(body);
        assert_eq!(found[0].code, "E1001", "{body}");
    }
    let comma = "let s = { 5, }; return other.println(s);";
    assert!(read("import other;\n", comma).is_ok());
}
