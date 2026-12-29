// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The two sides of the rule. A row of `REFUSED` gives two answers on the two back ends, a row of
//! `TAKEN` one; both were run on both.

use super::*;

const HEAD: &str = "import std.vec;
struct Row { v: Vec, n: i64 }
fn grow(v: Vec) -> i64 { let mut w: Vec = v; w = vec_push(w, 1); return vec_len(w); }
fn add(v: Vec, x: i64) -> Vec { return vec_push(v, x); }
fn some(v: Vec, x: i64) -> Vec { if x < 0 { return v; } return vec_push(v, x); }
fn same(v: Vec) -> Vec { return v; }
fn pack(v: Vec) -> Row { return Row { v: v, n: 1 }; }
fn fill(n: i64) -> Vec { let mut o: Vec = vec_new(); for i in 0..n { o = vec_push(o, i); } return o; }
";
const A: &str = "let mut a: Vec = vec_push(vec_new(), 5); ";

const REFUSED: [(&str, &str, &str); 22] = [
    (
        "another name",
        A,
        "let b: Vec = vec_push(a, 7); print(vec_len(a));",
    ),
    (
        "an operand",
        A,
        "print(vec_len(vec_push(a, 7))); print(vec_len(a));",
    ),
    ("a dropped result", A, "vec_push(a, 7); print(vec_len(a));"),
    (
        "a dropped result in a branch",
        A,
        "if vec_len(a) > 0 { vec_push(a, 7); } print(vec_len(a));",
    ),
    (
        "a second name",
        A,
        "let b: Vec = a; a = vec_push(a, 7); print(vec_len(b));",
    ),
    (
        "a function that changes",
        A,
        "print(grow(a)); print(vec_len(a));",
    ),
    (
        "a function that gives back",
        A,
        "let b: Vec = add(a, 3); print(vec_len(a));",
    ),
    (
        "a name that is given back",
        A,
        "let mut b: Vec = same(a); b = vec_push(b, 7); print(vec_len(a));",
    ),
    (
        "a loop",
        A,
        "let mut b: Vec = vec_new(); for i in 0..3 { b = vec_push(a, i); } print(vec_len(b));",
    ),
    (
        "a branch",
        A,
        "let mut b: Vec = vec_new(); if vec_len(a) > 0 { b = vec_push(a, 1); } print(vec_len(a));",
    ),
    (
        "a record holds it",
        A,
        "let r: Row = Row { v: a, n: 1 }; a = vec_push(a, 7); print(vec_len(r.v));",
    ),
    (
        "a field that changes",
        A,
        "let mut r: Row = Row { v: a, n: 1 }; r.v = vec_push(r.v, 7); print(vec_len(a));",
    ),
    (
        "a function that stores",
        A,
        "let r: Row = pack(a); a = vec_push(a, 7); print(vec_len(r.v));",
    ),
    (
        "a list holds it",
        A,
        "let mut l: array<Vec> = []; l.push(a); a = vec_push(a, 7); print(vec_len(l[0]));",
    ),
    (
        "a list literal holds it",
        A,
        "let l: array<Vec> = [a]; a = vec_push(a, 7); print(vec_len(l[0]));",
    ),
    (
        "a list literal holds both",
        A,
        "let l: array<Vec> = [a, vec_push(a, 6)]; print(vec_len(l[0]));",
    ),
    (
        "a branch that ends in it",
        A,
        "let r: Row = Row { v: if vec_len(a) > 3 { vec_new() } else { vec_push(a, 4) }, n: 2 }; a = vec_push(a, 1); print(vec_len(r.v));",
    ),
    (
        "a field elsewhere",
        "let r: Row = Row { v: vec_new(), n: 1 }; ",
        "let b: Vec = vec_push(r.v, 7); print(vec_len(r.v));",
    ),
    (
        "an element elsewhere",
        "let l: array<Vec> = [vec_new()]; ",
        "let b: Vec = vec_push(l[0], 7); print(vec_len(l[0]));",
    ),
    (
        "a name of a field",
        "let r: Row = Row { v: vec_new(), n: 1 }; ",
        "let mut b: Vec = r.v; b = vec_push(b, 7); print(vec_len(r.v));",
    ),
    (
        "a name of an element",
        "let l: array<Vec> = [vec_new()]; ",
        "let mut b: Vec = l[0]; b = vec_push(b, 7); print(vec_len(l[0]));",
    ),
    (
        "the name of a loop",
        "let l: array<Vec> = [vec_new()]; ",
        "for v in l { let mut w: Vec = v; w = vec_push(w, 7); } print(vec_len(l[0]));",
    ),
];

const TAKEN: [(&str, &str, &str); 13] = [
    (
        "the same place",
        A,
        "for i in 0..9 { a = vec_push(a, i); } print(vec_len(a));",
    ),
    (
        "the old name is hidden",
        A,
        "let a: Vec = vec_push(a, 4); print(vec_len(a));",
    ),
    (
        "the old name is not read",
        A,
        "let b: Vec = vec_push(a, 7); print(vec_len(b));",
    ),
    (
        "a chain",
        A,
        "a = vec_push(vec_push(a, 1), 2); print(vec_len(a));",
    ),
    (
        "a chain of a new value",
        "",
        "let b: Vec = vec_push(vec_push(vec_new(), 5), 6); print(vec_len(b));",
    ),
    (
        "the same field",
        "let mut r: Row = Row { v: vec_new(), n: 1 }; ",
        "for i in 0..6 { r.v = vec_push(r.v, i); r.n += vec_len(r.v); } print(r.n);",
    ),
    (
        "the same element",
        "let mut l: array<Vec> = [vec_new(), vec_new()]; ",
        "l[1] = vec_push(vec_push(l[1], 8), 9); print(vec_len(l[1]));",
    ),
    (
        "a function back into the place",
        A,
        "a = add(a, 3); a = some(a, 4); a = some(a, 5); print(vec_len(a));",
    ),
    (
        "a branch back into the place",
        A,
        "a = if vec_len(a) > 3 { a } else { vec_push(a, 4) }; print(vec_len(a));",
    ),
    (
        "the result of a function",
        "",
        "let a: Vec = fill(5); print(vec_len(a)); print(vec_len(a));",
    ),
    (
        "a second name and no change",
        A,
        "let b: Vec = a; print(vec_len(b)); print(vec_len(a));",
    ),
    (
        "a read in front of the change",
        A,
        "while vec_len(a) < 5 { let n: i64 = vec_len(a); a = vec_push(a, n * 2); } print(vec_len(a));",
    ),
    (
        "a push of a list of numbers",
        "let mut a: array<i64> = []; ",
        "a.push(3); a.push(4); let b: array<i64> = a; b.push(5); print(a.len());",
    ),
];

fn refused(body: &str) -> Option<(usize, Option<String>)> {
    let source = format!("{HEAD}fn main() -> i64 {{ {body} return 0; }}\n");
    let ast = crate::parser::parse(&source).expect(&source);
    let said = refuse_second_names(&ast, &source, true).err()?;
    assert_eq!(said.construct, CHANGED_ARGUMENT);
    Some((said.at?, said.function))
}

#[test]
fn a_change_whose_old_value_is_read_is_refused_in_main() {
    for (name, start, body) in REFUSED {
        let said = refused(&format!("{start}{body}"));
        let function = said.and_then(|(_, function)| function);
        assert_eq!(function.as_deref(), Some("main"), "{name}: {body}");
    }
}

#[test]
fn a_change_that_nobody_can_tell_is_taken() {
    for (name, start, body) in TAKEN {
        assert_eq!(refused(&format!("{start}{body}")), None, "{name}: {body}");
    }
}

#[test]
fn a_field_of_a_parameter_is_refused_at_its_own_call() {
    let source = "struct Row { v: Vec, n: i64 }
fn tail(r: Row) -> Vec { return vec_push(r.v, 9); }
fn main() -> i64 { return 0; }";
    let ast = crate::parser::parse(source).expect(source);
    let said = refuse_second_names(&ast, source, true).expect_err("refused");
    assert_eq!(said.function.as_deref(), Some("tail"));
    assert_eq!(said.at, source.find("vec_push"));
}

#[test]
fn a_function_of_the_program_is_none_of_std_and_an_older_compiler_keeps_its_refusal() {
    let own = "fn vec_push(a: i64, b: i64) -> i64 { return a + b; }
fn main() -> i64 { let a: i64 = 3; let b: i64 = vec_push(a, 7); return a + b; }";
    let ast = crate::parser::parse(own).expect(own);
    assert!(refuse_second_names(&ast, own, true).is_ok());
    let std = "fn main() -> i64 { let a = vec_new(); vec_push(a, 7); return 0; }";
    let ast = crate::parser::parse(std).expect(std);
    assert!(refuse_second_names(&ast, std, false).is_ok());
    assert!(refuse_second_names(&ast, std, true).is_err());
}
