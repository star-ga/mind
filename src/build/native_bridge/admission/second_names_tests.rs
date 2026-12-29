// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The two sides of the rule for a function of std that changes its first argument
//! (`type_checker/push_alias/strict/roots.rs`). The table of these functions is one for lists, maps
//! and texts, so the forms stand here for the one or the other of them.

use super::*;

const HEAD: &str = "import std.vec; import std.string;
struct Row { v: Vec, n: i64 }
fn same(v: Vec) -> Vec { return v; }
fn pack(v: Vec) -> Row { return Row { v: v, n: 1 }; }
fn held(r: Row) -> Vec { return r.v; }
fn into(v: Vec, r: Row) { r.v = v; }
fn kept(l: array<Vec>) -> Vec { let mut o: Vec = vec_new(); o = vec_push(o, 1); l.push(o); return o; }
fn through(v: Vec, r: Row) { into(v, r); }
fn sum(v: Vec) -> i64 { let mut s: i64 = 0; for i in 0..vec_len(v) { s += vec_get(v, i); } return s; }
fn fill(n: i64) -> Vec { let mut o: Vec = vec_new(); for i in 0..n { o = vec_push(o, i); } return o; }
fn title(n: i64) -> String { let mut s: String = string_push_i64(\"n \", n); s = string_push_str(s, \"!\"); return s; }
fn shown(s: String) -> i64 { print(s); return string_len(s); }
";
const A: &str = "let mut a: Vec = vec_push(vec_new(), 5); ";
const S: &str = "let mut s: String = \"ab\"; ";
const R: &str = "let mut r: Row = Row { v: vec_new(), n: 1 }; ";
const L: &str = "let mut l: array<Vec> = [vec_new()]; ";

/// Refused at its call, also where the two back ends would give one answer.
const REFUSED: [(&str, &str, &str); 35] = [
    (
        "another name",
        A,
        "let b: Vec = vec_push(a, 7); print(vec_len(a));",
    ),
    (
        "another name, the old one not read",
        A,
        "let b: Vec = vec_push(a, 7); print(vec_len(b));",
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
        "a second name in front",
        A,
        "let b: Vec = a; a = vec_push(a, 7); print(vec_len(b));",
    ),
    (
        "a view",
        A,
        "let view = a; let w = vec_push(a, 5); print(vec_len(view));",
    ),
    (
        "a name that is given back",
        A,
        "let mut b: Vec = same(a); b = vec_push(b, 7); print(vec_len(a));",
    ),
    (
        "a loop into another name",
        A,
        "let mut b: Vec = vec_new(); for i in 0..3 { b = vec_push(a, i); } print(vec_len(b));",
    ),
    (
        "a branch into another name",
        A,
        "let mut b: Vec = vec_new(); if vec_len(a) > 0 { b = vec_push(a, 1); } print(vec_len(a));",
    ),
    (
        "a branch back to the name",
        A,
        "a = if vec_len(a) > 3 { a } else { vec_push(a, 4) }; print(vec_len(a));",
    ),
    (
        "a record holds it",
        A,
        "let r: Row = Row { v: a, n: 1 }; a = vec_push(a, 7); print(vec_len(r.v));",
    ),
    (
        "a function that stores",
        A,
        "let r: Row = pack(a); a = vec_push(a, 7); print(vec_len(r.v));",
    ),
    (
        "a function that stores through another one",
        A,
        "let r: Row = pack(vec_new()); through(a, r); a = vec_push(a, 7); print(vec_len(r.v));",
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
        "let r: Row = Row { v: if vec_len(a) > 3 { vec_new() } else { vec_push(a, 4) }, n: 2 }; print(vec_len(r.v));",
    ),
    ("a field", R, "r.v = vec_push(r.v, 7); print(vec_len(r.v));"),
    (
        "a field elsewhere",
        R,
        "let b: Vec = vec_push(r.v, 7); print(vec_len(r.v));",
    ),
    (
        "an element",
        L,
        "l[0] = vec_push(l[0], 7); print(vec_len(l[0]));",
    ),
    (
        "an element elsewhere",
        L,
        "let b: Vec = vec_push(l[0], 7); print(vec_len(l[0]));",
    ),
    (
        "a name of a field",
        R,
        "let mut b: Vec = r.v; b = vec_push(b, 7); print(vec_len(r.v));",
    ),
    (
        "a name of a field through a function",
        R,
        "let mut b: Vec = held(r); b = vec_push(b, 7); print(vec_len(r.v));",
    ),
    (
        "the result of a function that keeps it",
        L,
        "let mut b: Vec = kept(l); b = vec_push(b, 7); print(vec_len(l[1]));",
    ),
    (
        "a name of an element",
        L,
        "let mut b: Vec = l[0]; b = vec_push(b, 7); print(vec_len(l[0]));",
    ),
    (
        "the name of a loop",
        L,
        "for v in l { let mut w: Vec = v; w = vec_push(w, 7); } print(vec_len(l[0]));",
    ),
    (
        "the variable of a loop",
        L,
        "for v in l { v = vec_push(v, 7); } print(vec_len(l[0]));",
    ),
    (
        "a second name in the loop of the change",
        A,
        "let mut b: Vec = a; for i in 0..3 { a = vec_push(a, i); b = a; } print(vec_len(b));",
    ),
    (
        "a store in the loop of the change",
        "",
        "let mut a: Vec = vec_new(); let mut l: array<Vec> = []; for i in 0..3 { a = vec_push(a, i); l.push(a); } print(vec_len(l[0]));",
    ),
    (
        "a change behind the second name in another arm",
        A,
        "let mut b: Vec = vec_new(); if vec_len(a) > 3 { b = a; } else { a = vec_push(a, 4); } print(vec_len(b));",
    ),
    (
        "a new name in an inner block",
        A,
        "if vec_len(a) > 0 { let a: Vec = vec_push(a, 4); print(vec_len(a)); } print(vec_len(a));",
    ),
    (
        "a text under another name",
        S,
        "let t: String = string_push_byte(s, 67); print(string_len(s));",
    ),
    (
        "a text with a second name",
        S,
        "let t: String = s; s = string_push_str(s, \"c\"); print(string_len(t));",
    ),
    (
        "a text in a loop with its second name",
        S,
        "let mut t: String = \"\"; while string_len(s) < 9 { s = string_push_str(s, \"c\"); t = s; } print(string_len(t));",
    ),
];

const TAKEN: [(&str, &str, &str); 23] = [
    (
        "the same name",
        A,
        "for i in 0..9 { a = vec_push(a, i); } print(vec_len(a));",
    ),
    (
        "the old name is hidden",
        A,
        "let a: Vec = vec_push(a, 4); print(vec_len(a));",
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
        "the result of a function",
        "",
        "let mut a: Vec = fill(5); a = vec_push(a, 1); print(sum(a)); print(vec_len(a));",
    ),
    (
        "a second name and no change",
        A,
        "let b: Vec = a; print(vec_len(b)); print(vec_len(a));",
    ),
    (
        "a read in front of the change",
        A,
        "while vec_len(a) < 5 { let n: i64 = sum(a); a = vec_push(a, n * 2); } print(vec_len(a));",
    ),
    (
        "a push of a list of numbers",
        "let mut a: array<i64> = []; ",
        "a.push(3); a.push(4); let b: array<i64> = a; b.push(5); print(a.len());",
    ),
    (
        "a second name behind the last change",
        A,
        "a = vec_push(a, 7); let b: Vec = a; print(vec_len(b) + vec_len(a));",
    ),
    (
        "a field behind the last change",
        R,
        "let mut a: Vec = vec_new(); for i in 0..5 { a = vec_push(a, i); } r.v = a; print(vec_len(r.v));",
    ),
    (
        "a record behind the last change",
        A,
        "for i in 0..5 { a = vec_push(a, i); } let r: Row = Row { v: a, n: 2 }; print(vec_len(r.v));",
    ),
    (
        "a list behind the last change",
        A,
        "a = vec_push(a, 7); let l: array<Vec> = [a, vec_new()]; print(vec_len(l[0]));",
    ),
    (
        "a function that keeps it, behind the last change",
        A,
        "a = vec_push(a, 7); let r: Row = pack(a); through(a, r); print(vec_len(r.v));",
    ),
    (
        "a second name behind the change in another arm",
        A,
        "let mut b: Vec = vec_new(); if vec_len(a) > 3 { a = vec_push(a, 4); } else { b = a; } print(vec_len(b));",
    ),
    (
        "a value of its own in each round",
        "",
        "let mut n: i64 = 0; let mut l: array<Vec> = []; for i in 0..3 { let mut a: Vec = vec_new(); a = vec_push(a, i); l.push(a); } print(vec_len(l[2]));",
    ),
    (
        "a new value for the name",
        A,
        "a = vec_push(a, 7); a = vec_new(); a = vec_push(a, 1); print(vec_len(a));",
    ),
    (
        "two names of one spelling",
        "",
        "if fill(1).len > 0 { let mut a: Vec = vec_new(); a = vec_push(a, 1); let b: Vec = a; print(vec_len(b)); } let mut a: Vec = vec_new(); a = vec_push(a, 2); print(vec_len(a));",
    ),
    (
        "a text",
        S,
        "s = string_push_str(s, \"cd\"); s = string_push_byte(string_push_i64(s, 7), 33); print(string_len(s));",
    ),
    (
        "a text that is shown",
        S,
        "for i in 0..3 { s = string_push_byte(s, 65 + i); print(shown(s)); print(s); if string_eq(s, \"abA\") == 1 { print(1); } }",
    ),
    (
        "a text of a function",
        "",
        "let mut s: String = title(4); s = string_push_str(s, \"?\"); print(s);",
    ),
    (
        "a new text as an argument",
        "",
        "print(shown(string_push_i64(\"AMMO \", 60))); print(shown(string_push_str(string_slice_from(\"abc\", 1), \"d\")));",
    ),
    (
        "a text of a choice",
        S,
        "let t: String = if string_len(s) > 1 { string_push_byte(\"ab\", 99) } else { \"bench\" }; print(t);",
    ),
    (
        "a number of std",
        "",
        "let n: i64 = 5; let c: i64 = string_push_capacity(n, 16); print(c + n);",
    ),
];

fn refused(source: &str) -> Option<(usize, Option<String>)> {
    let ast = crate::parser::parse(source).expect(source);
    let said = refuse_second_names(&ast, source, true).err()?;
    assert_eq!(said.construct, CHANGED_ARGUMENT);
    Some((said.at?, said.function))
}

fn in_main(start: &str, body: &str) -> Option<(usize, Option<String>)> {
    refused(&format!(
        "{HEAD}fn main() -> i64 {{ {start}{body} return 0; }}\n"
    ))
}

#[test]
fn a_change_without_its_own_root_is_refused_in_main() {
    for (name, start, body) in REFUSED {
        let function = in_main(start, body).and_then(|(_, function)| function);
        assert_eq!(function.as_deref(), Some("main"), "{name}: {body}");
    }
}

#[test]
fn a_change_that_goes_back_to_its_root_is_taken() {
    for (name, start, body) in TAKEN {
        assert_eq!(in_main(start, body), None, "{name}: {body}");
    }
}

/// The result of a function: the root is a local of it, and the value goes out behind each change.
#[test]
fn a_function_changes_no_value_of_its_caller() {
    for (name, function, call) in [
        (
            "a parameter",
            "fn f(v: Vec) -> Vec { return vec_push(v, 9); }",
            "vec_push(v",
        ),
        (
            "a parameter back to its name",
            "fn f(v: Vec) -> i64 { v = vec_push(v, 9); return vec_len(v); }",
            "vec_push(v",
        ),
        (
            "a name of a parameter",
            "fn f(v: Vec) -> i64 { let mut w: Vec = v; w = vec_push(w, 1); return vec_len(w); }",
            "vec_push(w",
        ),
        (
            "a new name of a parameter",
            "fn f(v: Vec) -> i64 { let v: Vec = vec_push(v, 1); return vec_len(v); }",
            "vec_push(v",
        ),
        (
            "a field of a parameter",
            "struct Row { v: Vec, n: i64 }\nfn f(r: Row) -> Vec { return vec_push(r.v, 9); }",
            "vec_push(r",
        ),
        (
            "a text of the caller",
            "fn f(s: String) -> i64 { let t: String = string_push_byte(s, 67); return string_len(t); }",
            "string_push_byte(s",
        ),
        (
            "a result in the loop of the change",
            "fn f(n: i64) -> Vec { let mut v: Vec = vec_new(); for i in 0..n { v = vec_push(v, i); if i > 3 { return v; } } return v; }",
            "vec_push(v",
        ),
        (
            "a result in front of a change",
            "fn f(n: i64) -> Vec { let mut v: Vec = vec_new(); if n > 3 { return v; } v = vec_push(v, n); return v; }",
            "vec_push(v",
        ),
    ] {
        let source = format!("{function}\nfn main() -> i64 {{ return 0; }}");
        let (at, of) = refused(&source).expect(name);
        assert_eq!(
            (Some(at), of.as_deref()),
            (source.find(call), Some("f")),
            "{name}"
        );
    }
    for function in [
        "fn f(n: i64) -> Vec { let mut v: Vec = vec_new(); for i in 0..n { v = vec_push(v, i); } return v; }",
        "fn f(n: i64) -> Vec { let mut v: Vec = vec_new(); v = vec_push(v, n); v }",
        "fn f(n: i64) -> String { return string_push_i64(\"n\", n); }",
        "fn f(n: i64) -> Vec { if n > 3 { return vec_new(); } let mut v: Vec = vec_new(); v = vec_push(v, n); return v; }",
    ] {
        let source =
            format!("{function}\nfn main() -> i64 {{ let mut a = f(2); a = f(3); return 0; }}");
        assert_eq!(refused(&source), None, "{function}");
    }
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
