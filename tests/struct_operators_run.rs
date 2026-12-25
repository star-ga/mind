// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! No operator takes two records, and `-` and `~` take none: each is E2005, once, at the operator,
//! in every command. `p == q` compared the addresses of two records and was false for equal
//! fields, `p < r` ordered the addresses, and `a + b` made an address that the program then read.
//! Beside a number a record keeps what `tests/struct_operators_kept_run.rs` shows.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test struct_operators_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_build, assert_wrong_program};
use common::{require_mindc, scratch_dir};
use std::process::Command;

const DECLS: &str = "struct P { x: i64, y: i64 }\nstruct O { p: P }\ntype A = P;\n\
    enum E { U, V }\nfn mk(x: i64) -> P { return P { x: x, y: 2 }; }\n";

/// Line and column of each error of `mindc check`, with its text.
fn errors(stem: &str, source: &str) -> Vec<(usize, usize, String)> {
    let dir = scratch_dir("struct_operators").join(stem);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), source).expect("source");
    let out = Command::new(require_mindc())
        .args(["check", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc check");
    let text = [out.stdout, out.stderr].concat();
    let text = String::from_utf8_lossy(&text).into_owned();
    let rows = text.lines().filter_map(|line| {
        let mut parts = line.strip_prefix("main.mind:")?.splitn(3, ':');
        let mut number = || parts.next()?.parse::<usize>().ok();
        let place = (number()?, number()?);
        let message = parts.next()?.to_string();
        (!message.contains("fmt::drift")).then_some((place.0, place.1, message))
    });
    rows.collect()
}

#[test]
fn every_operator_on_a_struct_is_refused_once_at_the_operator() {
    let binary = [
        "+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "&", "|", "^", "<<", ">>",
    ];
    for (at, op) in binary.iter().enumerate() {
        let source = format!(
            "{DECLS}fn f(p: P, q: P) -> i64 {{\n    let r = p {op} q;\n    return 0;\n}}\n"
        );
        let found = errors(&format!("binary_{at}"), &source);
        let [(line, column, message)] = &found[..] else {
            panic!("{op}: one error, not {found:?}");
        };
        assert_eq!((*line, *column), (7, 15), "{op}: {message}");
        let text = format!("the operator `{op}` does not take a value of the type `P`");
        assert!(message.contains(&text), "{op}: {message}");
        assert!(message.contains("E2005"), "{op}: {message}");
    }
    for (at, (left, column)) in [
        ("mk(1)", 19),
        ("(p)", 17),
        ("P { x: 1, y: 2 }", 30),
        ("o.p", 17),
    ]
    .iter()
    .enumerate()
    {
        let source = format!(
            "{DECLS}fn f(p: P, o: O) -> i64 {{\n    let r = {left} == p;\n    return 0;\n}}\n"
        );
        let found = errors(&format!("left_{at}"), &source);
        assert_eq!(found.len(), 1, "{left}: {found:?}");
        assert_eq!((found[0].0, found[0].1), (7, *column), "{left}: {found:?}");
    }
    // `!p` asks for the null that ends a list.
    for (at, op) in ["-", "~"].iter().enumerate() {
        let source =
            format!("{DECLS}fn f(p: P) -> i64 {{\n    let r = {op}p;\n    return 0;\n}}\n");
        let found = errors(&format!("unary_{at}"), &source);
        assert_eq!(found.len(), 1, "{op}: {found:?}");
        assert_eq!((found[0].0, found[0].1), (7, 13), "{op}: {found:?}");
        assert!(found[0].2.contains("E2005"), "{op}: {found:?}");
    }
}

#[test]
fn every_command_refuses_the_operator() {
    let score = "let p = P { x: 1, y: 2 }; let q = P { x: 1, y: 2 };";
    for (stem, body) in [
        ("equal", "if p == q { return 1; } return 0;"),
        ("not_equal", "if p != q { return 1; } return 0;"),
        ("less", "if p < q { return 1; } return 0;"),
        ("sum", "let r = p + q; return r.x;"),
        ("bits", "return (p & q) as i64;"),
        ("sign", "let r = -p; return r.x;"),
        (
            "in_loop",
            "let mut n: i64 = 0; while n < 2 { if p == q { n = 5; } n = n + 1; } return n;",
        ),
    ] {
        let main = format!("{DECLS}fn score() -> i64 {{ {score} {body} }}");
        assert_wrong_program(stem, &main, &[], "E2005");
    }
}

/// Each form that gives a struct value, on one side of the operator only.
#[test]
fn a_struct_value_of_every_form_is_refused() {
    let lib = "pub struct L { k: i64 }\npub fn ml() -> L { return L { k: 1 }; }\n\
        pub enum Q { A, B(i64) }\npub fn mq() -> Q { return Q::B(1); }\n";
    for (stem, body) in [
        ("call", "if mk(1) == mk(1) { return 1; } return 0;"),
        (
            "literal",
            "if P { x: 1, y: 2 } == mk(1) { return 1; } return 0;",
        ),
        (
            "field",
            "let o = O { p: mk(1) }; if o.p == mk(1) { return 1; } return 0;",
        ),
        (
            "element",
            "let a: array<P> = [mk(1), mk(2)]; if a[0] == a[1] { return 1; } return 0;",
        ),
        (
            "alias",
            "let a: A = mk(1); let b: A = mk(1); if a == b { return 1; } return 0;",
        ),
        (
            "paren",
            "let p = mk(1); if (p) == (p) { return 1; } return 0;",
        ),
        ("right", "let p = mk(1); if 5 < p { return 1; } return 0;"),
        ("compound", "let mut p = mk(1); p += mk(2); return p.x;"),
        (
            "import",
            "if lib_a.ml() == lib_a.ml() { return 1; } return 0;",
        ),
    ] {
        let main = format!("use lib_a;\n{DECLS}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[("lib_a", lib)], "E2005");
    }
    let main =
        "use lib_a;\nfn score() -> i64 { if lib_a.mq() == lib_a.mq() { return 1; } return 0; }";
    assert_wrong_program("import_enum", main, &[("lib_a", lib)], "E2005");
}

/// A value keeps its type through each form that gives it. `+` and `-` are for the address of a part
/// (`plain_enum_run`), so another operator shows it.
#[test]
fn a_type_that_a_form_hides_is_still_refused() {
    let decls = "fn may(x: i64) -> Option<P> { return Some(mk(x)); }\n\
        fn res(x: i64) -> Result<P, i64> { return Ok(mk(x)); }\n\
        fn same<T>(x: T) -> T { return x; }\nenum N { R { a: i64 }, Z }\n";
    for (stem, extra, body) in [
        (
            "unwrap",
            "",
            "if may(1).unwrap() < may(2).unwrap() { return 1; } return 0;",
        ),
        (
            "unwrap_equal",
            "",
            "if may(1).unwrap() == may(1).unwrap() { return 1; } return 0;",
        ),
        (
            "closure",
            "",
            "let p = mk(4); let f = |p; x: i64| -> i64 { p * x }; return f(1);",
        ),
        (
            "branches",
            "",
            "let k = 1; let n = if k == 1 { N::R { a: 3 } } else { N::Z }; return n + 1;",
        ),
        (
            "two_types",
            "enum G { U = 4, V }\n",
            "let k = 1; let n = if k == 1 { G::V } else { 3 }; return n + 1;",
        ),
        ("later", "", "let mut n = 0; n = mk(3); return n + 1;"),
        ("generic", "", "return same(mk(1)) * 2;"),
        (
            "generic_body",
            "fn sum<T>(x: T, y: T) -> T { return x + y; }\n",
            "return sum(mk(1), mk(2)).x;",
        ),
        (
            "no_result_type",
            "fn open(x: i64) { return mk(x); }\n",
            "return open(1) * 2;",
        ),
        (
            "question",
            "fn tried() -> Result<i64, i64> { let r = res(3); let p = r?; return Ok(p * 2); }\n",
            "return 0;",
        ),
        (
            "vector",
            "fn each(v: Vec<P>) -> i64 { let mut n: i64 = 0; for p in v { n = p * 2; } return n; }\n",
            "return 0;",
        ),
        (
            "vector_get",
            "fn first(v: Vec<P>) -> i64 { return v.get(0) * 2; }\n",
            "return 0;",
        ),
    ] {
        let main = format!("{DECLS}{decls}{extra}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[], "E2005");
    }
}

/// The fields of a struct, tuples, arrays, strings and enums keep their operators.
#[test]
fn the_other_types_keep_their_operators() {
    let main = format!(
        "{DECLS}fn score() -> i64 {{\n\
         let p = mk(1);\nlet q = mk(1);\nlet s = \"ab\";\nlet e = E::V;\n\
         if p.x == q.x && p.y + q.y == 4 && -p.x < 0 && s == \"ab\" && e == E::V {{ return 1; }}\n\
         return 0;\n}}"
    );
    assert_both_true("others", &main, &[]);
    let tuple = "fn score() -> i64 { let t = (1, 2); let u = (1, 2); return (t.0 == u.0) as i64; }";
    assert_build("tuple", tuple, &[], 1);
}

/// The program of `rows`, each one a value and the body of a function that gives it: `score()` is 1
/// when all are right, else 10 and the place of the first one that is not.
fn of_rows(decls: &str, rows: &[&str]) -> String {
    let (mut functions, mut calls) = (decls.to_string(), String::new());
    for (at, row) in rows.iter().enumerate() {
        let (value, body) = row.split_once(": ").expect("a value and a body");
        functions += &format!("fn r{at}() -> i64 {{ {body} }}\n");
        calls += &format!("if r{at}() != ({value}) {{ return {}; }}\n", at + 10);
    }
    format!("{functions}fn score() -> i64 {{\n{calls}return 1;\n}}\n")
}

/// The compiler does not find the type of a payload in an arm that the value never takes, of a
/// value behind 64 levels of nesting, and of a generic result that no argument gives. That is no
/// reason for a refusal: an operator, a cast and a comparison stay as they were in 0.10.6.
#[test]
fn a_value_of_a_type_that_is_not_known_keeps_its_operators() {
    let arms = (0..70).map(|at| format!("if op == {at} {{ {} }} else ", at + 1));
    let table = arms.collect::<String>() + "{ 0 }";
    let decls = format!(
        "enum E {{ U, V }}\nfn deflt<T>(n: i64) -> T {{ return n; }}\n\
         fn yes(b: bool) -> i64 {{ if b {{ return 1; }} return 0; }}\n\
         fn table(op: i64) -> i64 {{ let cost = {table}; return cost + 1; }}\n\
         fn operand(op: i64) -> i64 {{ return ({table}) + 1; }}\n\
         fn number(op: i64) -> i64 {{ let cost = {table}; return cost as i64; }}\n"
    );
    let operators = vec![
        "6: let o = Ok(5); return match o { Ok(v) => v + 1, Err(e) => e + 2 };",
        "7: let o = Err(5); return match o { Ok(v) => v + 1, Err(e) => e + 2 };",
        "0: let o = None; return match o { Some(v) => v + 1, None => 0 };",
        "5: let r = Ok(5); return match r { Ok(v) => v, Err(e) => 0 - e };",
        "1: let r = Ok(1); return match r { Ok(v) => v, Err(e) => if e > 3 { 1 } else { 2 } };",
        "6: let mut o = Ok(5); if 1 == 2 { o = Ok(7); } \
         return match o { Ok(v) => v + 1, Err(e) => 0 - e };",
        "5: let o = Ok(5); return match o { Ok(v) => v, Err(e) => yes(e == 3) };",
        "70: return table(68);",
        "70: return operand(68);",
        "6: let x = deflt(5); return x + 1;",
        "-5: let x = deflt(5); return -x;",
        "7: let x = deflt(5); return x | 2;",
        "10: let x = deflt(5); return x << 1;",
        "1: let x = deflt(5); return yes(x < 6);",
        "1: let x = deflt(5); let n: i64 = 5; return yes(x == n);",
        "1: let x = deflt(1); return yes(x == E::V);",
    ];
    let casts = vec![
        "5: let x = deflt(5); return x as i64;",
        "44: let x = deflt(300); return x as u8 as i64;",
        "5: let o = Ok(5); return match o { Ok(v) => v, Err(e) => e as i64 };",
        "69: return number(68);",
    ];
    let unit = vec!["5: let o = Ok(5); return match o { Ok(v) => v, Err(e) => yes(e == ()) };"];
    for (stem, mut rows) in [("operators", operators), ("casts", casts), ("unit", unit)] {
        let stem = format!("not_known_{stem}");
        assert_build(&stem, &of_rows(&decls, &rows), &[], 1);
        rows.push("0: return 1;");
        let last = i64::try_from(rows.len() + 9).expect("few rows");
        assert_build(&stem, &of_rows(&decls, &rows), &[], last);
    }
}

/// A variant without its enum in a pattern is one of the enum of the value, whatever other enum
/// has a variant of that name, and its number keeps its operators.
#[test]
fn a_bare_variant_in_a_pattern_is_one_of_the_value() {
    let main = "enum A { Lo(i64), Hi(i64) }\nenum B { Hi(i64), Lo(i64), No }\n\
        fn f(b: B) -> i64 { return match b { Hi(v) => v + 1, Lo(v) => v + 2, No => 0 }; }\n\
        fn score() -> i64 { if f(B::Lo(7)) == 9 && f(B::Hi(7)) == 8 { return 1; } return 0; }";
    assert_build("bare_variant", main, &[], 1);
}

/// Programs that were right before the border and stay: a null at the end of a list, the address of
/// a part, an enum beside one of its name with values, and a function with a name of `std.vec`.
#[test]
fn a_right_program_beside_the_border_keeps_its_value() {
    let list = "struct N { v: i64, next: N }\n\
        fn total(a: N) -> i64 { let mut c = a; let mut n: i64 = 0;\n\
        while c != 0 { n = n + c.v; c = c.next; } return n; }\nfn score() -> i64 {\n\
        let a = N { v: 3, next: 0 }; let b = N { v: 4, next: a };\n\
        if total(b) == 7 && !(b == 0) && b.next != 0 { return 1; } return 0; }";
    assert_build("null", list, &[], 1);
    let not = "struct P { x: i64 }\nfn mk() -> P { return P { x: 3 }; }\n\
        fn score() -> i64 { let p = mk(); if !p { return 0; } return 1; }";
    assert_build("not_null", not, &[], 1);
    let part = "struct P { x: i64, y: i64 }\nfn score() -> i64 { let p = P { x: 3, y: 5 };\n\
        if __mind_load_i64(p + 8) == 5 { return 1; } return 0; }";
    assert_build("part", part, &[], 1);
    let lib = "pub enum W { B(i64), X }\npub fn z() -> i64 { return 1; }\n\
        pub fn vec_push(x: i64, y: i64) -> i64 { return x * y; }\n";
    let main = "use std.vec;\nuse lib_a;\nenum W { X, Y }\nfn y() -> W { return W::Y; }\n\
        fn score() -> i64 { if y() == W::Y && y() != W::X && lib_a.vec_push(4, 5) + 1 == 21 {\n\
        return lib_a.z(); } return 0; }";
    assert_build("names", main, &[("lib_a", lib)], 1);
}

/// The compiler works out an operator on two arrays of literals by elements. Any other array is an
/// address, and `-`, `!` and `~` on an array have no lowering: E2005.
#[test]
fn an_operator_on_two_arrays_of_literals_works_by_elements() {
    let main = "const T: [i64; 3] = [1, 2, 3];\nfn score() -> i64 {\n\
        let a: [i64; 3] = [1, 2, 3]; let c = [4, 5, 6]; let d = c + a;\n\
        let e = d + T; let f = c & a; let g = c << a; let h = c % a;\n\
        if d[1] == 7 && e[1] == 9 && f[2] == 2 && g[1] == 20 && h[1] + 1 == 2 { return 1; }\n\
        return 0; }";
    assert_build("tables", main, &[], 1);
    let decls = "fn r() -> array<i64> { let a: array<i64> = [1, 2]; return a; }\n\
        fn p(a: array<i64>, c: array<i64>) -> i64 { let b = a + c; return b[1]; }\n";
    for (stem, body) in [
        (
            "grow_result",
            "let a = r(); let c = r(); let b = a + c; return b[1];",
        ),
        (
            "grow_store",
            "let mut a = [1, 2]; let c = [3, 4]; a = r(); let b = a + c; return b[1];",
        ),
        ("array_minus", "let a = [1, 2, 3]; let b = -a; return b[1];"),
    ] {
        let main = format!("{decls}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[], "E2005");
    }
}

/// Every other value that is the address of a record. The language compares a tuple, an array, an
/// `Option` and a `Result` by their parts: the text says that no back end builds that yet.
#[test]
fn a_comparison_of_two_addresses_is_refused() {
    let decls = "enum E { A, B(i64) }\nfn opt(x: i64) -> Option<i64> { return Some(x); }\n\
        fn pair() -> (i64, i64) { return (1, 2); }\n";
    let later = "is not built yet";
    let never = "does not take a value of";
    for (stem, body, text) in [
        ("arrays", "let a = [1, 2]; let r = a == [1, 2];", later),
        (
            "array_typed",
            "let a: array<i64> = [1]; let b: array<i64> = [1]; let r = a == b;",
            later,
        ),
        (
            "array_fixed",
            "let a: [i64; 2] = [1, 2]; let r = a == a;",
            later,
        ),
        ("payload", "let r = E::B(4) == E::B(4);", never),
        ("payload_unit", "let r = E::A == E::A;", never),
        ("payload_name", "let e = E::B(4); let r = e != E::A;", never),
        ("maps", "let m = { 1: 2 }; let r = m == m;", never),
        ("tuple_sum", "let r = pair() + pair();", never),
        ("array_less", "let a = [1, 2]; let r = a < a;", never),
        ("option_sign", "let r = -opt(1);", never),
    ] {
        let main = format!("{decls}fn score() -> i64 {{\n{body}\nreturn 0;\n}}");
        let found = errors(stem, &format!("{main}\n"));
        assert_eq!(found.len(), 1, "{stem}: {found:?}");
        assert!(found[0].2.contains(text), "{stem}: {found:?}");
        assert_wrong_program(stem, &main, &[], "E2005");
    }
    // A tuple, an `Option` and a `Result` compare by parts (`compound_equality_run`).
    for (stem, value) in [
        ("tuples", "(1, 2) == (1, 2)"),
        ("tuple_call", "!(pair() != pair())"),
        ("options", "Some(4) == Some(4)"),
        ("option_none", "!(opt(1) == None)"),
    ] {
        let main = format!("{decls}fn score() -> i64 {{ if {value} {{ return 1; }} return 0; }}");
        assert_both_true(&format!("by_parts_{stem}"), &main, &[]);
    }
    let source = "fn f(a: Vec<i64>, b: Vec<i64>) -> i64 {\n    let r = a == b;\n    return 0;\n}\n";
    let found = errors("vec", source);
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(
        found[0].2.contains("a value of the type `Vec`"),
        "{found:?}"
    );
    // An address that the standard library counts on.
    let source = "fn f(a: bytes) -> i64 {\n    if a <= 0 { return 0; }\n    return a + 8;\n}\n";
    let found = errors("bytes", source);
    assert!(!found.iter().any(|e| e.2.contains("E2005")), "{found:?}");
}

/// Two strings have `==` and `!=` only: the order operators compared their addresses, and `+`
/// added them.
#[test]
fn order_and_sum_of_two_strings_are_refused() {
    let head = "struct Q { a: String }\n\
        fn f(a: String, b: String, q: Q) -> i64 {\n    let c = \"ab\";\n";
    for (at, expr) in [
        "a + b",
        "a + \"x\"",
        "\"ab\" + \"cd\"",
        "c + c",
        "q.a + \"cd\"",
        "(a) < b",
        "a <= b",
        "c > \"x\"",
        "a >= b",
    ]
    .iter()
    .enumerate()
    {
        let source = format!("{head}    let r = {expr};\n    return 0;\n}}\n");
        let found = errors(&format!("strings_{at}"), &source);
        let [(line, _, message)] = &found[..] else {
            panic!("{expr}: one error, not {found:?}");
        };
        assert_eq!(*line, 4, "{expr}: {message}");
        assert!(message.contains("E2005"), "{expr}: {message}");
        assert!(message.contains("two strings"), "{expr}: {message}");
    }
    for (at, body) in [
        "s = s + \"cd\"; print(s);",
        "s += \"cd\"; print(s);",
        "let n: i64 = s + s; print(n);",
        "print(s + s);",
    ]
    .iter()
    .enumerate()
    {
        let source = format!("fn f() {{\n    let mut s = \"ab\";\n    {body}\n}}\n");
        let found = errors(&format!("string_store_{at}"), &source);
        assert!(
            found.iter().any(|(_, _, m)| m.contains("two strings")),
            "{body}: {found:?}"
        );
    }
    // Equality, the lengths, a string read as a number and an enum without a value stay.
    let kept = "enum C { R, G }\nfn score() -> i64 { let a = \"ab\"; let b = \"cd\"; \
        if a == b || a != \"ab\" { return 1; } if (a as i64) == 0 { return 2; } \
        let n = a.len() + b.len(); let k = C::R; let j = C::G; return n + (k + j); }";
    assert_build("strings_kept", kept, &[], 5);
}
