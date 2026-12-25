// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `[]` and `{}` at a place with a declared type behave as `array<T>.new()` and `map<K, V>.new()`.
//!
//! The empty literal took the trust in the declared type away: `let mut v: array<i64> = [];`,
//! `v.push(3)` and `print(v[0])` was refused, and the help named forms that were refused too. Each
//! row runs with both spellings. The programs with a string in a list of numbers stay refused.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test empty_literal_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Outcome, assert_refused, can_build, eval_outcome, printed_text};

/// A text stored in a list or a map of numbers: the refusal of the type mismatch.
const MISMATCH: &str = "E2001";
const LIST: &str = "array<i64>.new()";
const MAP: &str = "map<i64, i64>.new()";

/// A name, `[]` or `{}`, the same with `.new()`, declarations and a body with `@` for the value.
type Program<'a> = (&'a str, &'a str, &'a str, &'a str, &'a str);

/// The program with `value` for `@`; its `score()` is 1.
fn written(decls: &str, body: &str, value: &str) -> String {
    format!("{decls}\nfn score() -> i64 {{\n{body}\nreturn 1;\n}}\n").replace('@', value)
}

fn lines(values: &[i64]) -> String {
    values.iter().map(|value| format!("{value}\n")).collect()
}

/// The executables of both spellings write `want`.
fn assert_prints((name, literal, new, decls, body): Program, want: &str) {
    for (way, value) in [("literal", literal), ("new", new)] {
        let stem = format!("empty_literal_{name}_{way}");
        let main = written(decls, body, value);
        if let Some(text) = printed_text(&stem, &main) {
            assert_eq!(text, want, "{stem}\n{main}");
        }
    }
}

#[test]
fn a_list_from_an_empty_literal_keeps_its_type() {
    let values: [i64; 3] = [3, 14, 15];
    let pushes: String = values.map(|value| format!("v.push({value});\n")).concat();
    let list = "let mut v: array<i64> = @;\n";
    let (all, last) = (lines(&values), lines(&values[2..]));
    let of = |body: &str| format!("{list}{pushes}{body}");
    let holder = "struct S { xs: array<i64> }";
    let taken = "fn take(a: array<i64>) -> i64 {\nlet mut v: array<i64> = a;\n";
    let taken = format!("{taken}{pushes}for x in v {{ print(x); }}\nreturn 0;\n}}");
    let made = "fn make(c: bool) -> array<i64> { if c { return @; } return [1]; }";
    let added = "fn add(a: array<i64>, n: i64) -> array<i64> {\n\
                 let mut b: array<i64> = a;\nb.push(n);\nreturn b;\n}";
    let calls: String = values.map(|n| format!("v = add(v, {n});\n")).concat();
    let rounds = "for i in 0..3 { v.push(i * 5); }\nfor x in v { print(x); }";
    let rows: [(&str, &str, String, &str); 9] = [
        ("name", "", of("let n: i64 = v[2];\nprint(n);"), &last),
        (
            "last",
            "",
            of("let n: i64 = v[v.len() - 1];\nprint(n);"),
            &last,
        ),
        ("element", "", of("print(v[2]);"), &last),
        ("each", "", of("for x in v { print(x); }"), &all),
        ("rounds", "", format!("{list}{rounds}"), &lines(&[0, 5, 10])),
        ("argument", &taken, "let n: i64 = take(@);".into(), &all),
        (
            "result",
            made,
            format!("let mut v: array<i64> = make(true);\n{pushes}print(v[2]);"),
            &last,
        ),
        ("called", added, format!("{list}{calls}print(v[2]);"), &last),
        (
            "field",
            holder,
            "let mut s: S = S { xs: @ };\ns.xs.push(15);\nprint(s.xs[0]);".into(),
            &last,
        ),
    ];
    for (name, decls, body, want) in &rows {
        assert_prints((name, "[]", LIST, decls, body), want);
    }
}

#[test]
fn an_element_of_another_type_keeps_it_too() {
    let texts = "let mut v: array<string> = @;\nv.push(\"ab\");\n";
    let same =
        format!("{texts}v.push(\"ab\");\nif v[0] == v[1] {{ print(7); }} else {{ print(8); }}");
    let text = format!("{texts}print(v[0]);");
    let flags = "let mut v: array<bool> = @;\nv.push(false);\nv.push(true);\nprint(v[1]);";
    let string = "array<string>.new()";
    // `print` of a text writes its bytes and no line end, `println` adds one (`tests/io_calls_run.rs`).
    let line = format!("{texts}println(v[0]);");
    assert_prints(("text", "[]", string, "", &text), "ab");
    assert_prints(("text_line", "[]", string, "", &line), "ab\n");
    assert_prints(("same_text", "[]", string, "", &same), "7\n");
    assert_prints(("flag", "[]", "array<bool>.new()", "", flags), "1\n");
}

#[test]
fn a_map_and_a_set_from_an_empty_literal_keep_their_types() {
    let (key, value) = (2_i64, 41_i64);
    let want = lines(&[value]);
    let put = format!("m.insert({key}, {value});\nprint(m.get({key}));");
    let of = |first: &str| format!("{first}\n{put}");
    let taken = format!(
        "fn take(a: map<i64, i64>) -> i64 {{\n{}\nreturn 0;\n}}",
        of("let mut m: map<i64, i64> = a;")
    );
    let made = "fn make() -> map<i64, i64> { return @; }";
    let field = format!(
        "let mut s: S = S {{ m: @ }};\ns.m.insert({key}, {value});\nprint(s.m.get({key}));"
    );
    for (name, decls, body) in [
        ("map", "", of("let mut m: map<i64, i64> = @;")),
        (
            "map_in_parentheses",
            "",
            of("let mut m: map<i64, i64> = (@);"),
        ),
        (
            "map_assigned",
            "",
            of("let mut m: map<i64, i64> = { 9: 9 };\nm = @;"),
        ),
        (
            "map_argument",
            taken.as_str(),
            "let n: i64 = take(@);".to_string(),
        ),
        ("map_result", made, of("let mut m: map<i64, i64> = make();")),
        ("map_field", "struct S { m: map<i64, i64> }", field),
    ] {
        assert_prints((name, "{}", MAP, decls, &body), &want);
    }
    let by_text = "let mut m: map<string, i64> = @;\nm.insert(\"k\", 41);\nprint(m.get(\"k\"));";
    assert_prints(
        ("text_key", "{}", "map<string, i64>.new()", "", by_text),
        &want,
    );
    let of_text = "let mut m: map<i64, string> = @;\nm.insert(1, \"ab\");\nprint(m.get(1));";
    let text_map = "map<i64, string>.new()";
    let of_line = of_text.replace("print(", "println(");
    assert_prints(("text_value", "{}", text_map, "", of_text), "ab");
    assert_prints(("text_value_line", "{}", text_map, "", &of_line), "ab\n");
    let set = "let mut s: set<i64> = @;\ns.add(7);\ns.add(9);\nfor k in s { print(k); }";
    assert_prints(("set", "{}", "set<i64>.new()", "", set), &lines(&[7, 9]));
}

/// `mindc test` gives the same values, or refuses the form in both spellings: never another value.
#[test]
fn the_interpreter_gives_the_same_values() {
    let values: [i64; 3] = [3, 14, 15];
    let sum: i64 = values.iter().sum();
    let pushes: String = values.map(|value| format!("v.push({value});\n")).concat();
    let list = format!(
        "let mut v: array<i64> = @;\n{pushes}let mut t: i64 = 0;\n\
         for x in v {{ t = t + x; }}\nif t != {sum} {{ return 0; }}\nif v[2] != 15 {{ return 0; }}"
    );
    let texts = "let mut v: array<string> = @;\nv.push(\"ab\");\nv.push(\"ab\");\n\
                 if v[0] != v[1] { return 0; }";
    let map = "let mut m: map<i64, i64> = @;\nm.insert(2, 41);\nif m.get(2) != 41 { return 0; }";
    let mut ran = 0;
    for (name, literal, new, body) in [
        ("list", "[]", LIST, list.as_str()),
        ("texts", "[]", "array<string>.new()", texts),
        ("map", "{}", MAP, map),
    ] {
        for (way, value) in [("literal", literal), ("new", new)] {
            let stem = format!("empty_literal_test_{name}_{way}");
            match eval_outcome(&stem, &written("", body, value), &[]) {
                Outcome::Score(score) => assert_eq!(score, 1, "{stem}"),
                Outcome::Refused(log) => {
                    assert!(!log.contains("E2038"), "{stem}: the type is known\n{log}");
                    continue;
                }
                Outcome::Crash(log) => panic!("{stem}\n{log}"),
            }
            ran += 1;
        }
    }
    assert!(ran > 0, "`mindc test` ran no program");
}

/// A string in a list or a map of numbers would be printed as its address.
#[test]
fn a_string_in_a_list_of_numbers_stays_refused() {
    if !can_build() {
        return;
    }
    let field = "struct S { xs: array<i64> }";
    let called =
        "fn put(a: array<i64>) -> i64 {\nlet mut b: array<i64> = a;\nb.push(\"ab\");\nreturn 0;\n}";
    let list = "let mut v: array<i64> = @;\n";
    for (name, literal, new, decls, body) in [
        (
            "push",
            "[]",
            LIST,
            "",
            format!("{list}v.push(\"ab\");\nprint(v[0]);"),
        ),
        (
            "push_name",
            "[]",
            LIST,
            "",
            format!("{list}v.push(\"ab\");\nlet n: i64 = v[0];\nprint(n);"),
        ),
        (
            "push_round",
            "[]",
            LIST,
            "",
            format!("{list}for i in 0..2 {{ v.push(\"ab\"); }}\nprint(v[1]);"),
        ),
        (
            "push_called",
            "[]",
            LIST,
            called,
            format!("{list}let q: i64 = put(v);\nv.push(3);\nprint(v[0]);"),
        ),
        (
            "push_field",
            "[]",
            LIST,
            field,
            "let mut s: S = S { xs: @ };\ns.xs.push(\"ab\");\nprint(s.xs[0]);".into(),
        ),
        (
            "insert",
            "{}",
            MAP,
            "",
            "let mut m: map<i64, i64> = @;\nm.insert(1, \"ab\");\nprint(m.get(1));".into(),
        ),
        (
            "insert_key",
            "{}",
            MAP,
            "",
            "let mut m: map<i64, i64> = @;\nm.insert(\"ab\", 1);\nprint(m.len());".into(),
        ),
        (
            "add",
            "{}",
            "set<i64>.new()",
            "",
            "let mut s: set<i64> = @;\ns.add(\"ab\");\nprint(s.len());".into(),
        ),
        (
            "entry",
            "{1: \"ab\"}",
            "{2: \"cd\"}",
            "",
            "let m: map<i64, i64> = @;\nprint(m.len());".into(),
        ),
        (
            "element",
            "{\"ab\",}",
            "{\"cd\",}",
            "",
            "let s: set<i64> = @;\nprint(s.len());".into(),
        ),
        (
            "push_free",
            "[]",
            LIST,
            "",
            "let mut v: array<i64> = @;\nvec_push(v, \"ab\");\nprint(v[0]);".into(),
        ),
        (
            "insert_free",
            "{}",
            MAP,
            "",
            "let mut m: map<i64, i64> = @;\nmap_insert(m, 1, \"ab\");\nprint(m.get(1));".into(),
        ),
        (
            "map_index",
            "{}",
            MAP,
            "",
            "let mut m: map<i64, i64> = @;\nm[1] = \"ab\";\nprint(m.len());".into(),
        ),
    ] {
        for (way, value) in [("literal", literal), ("new", new)] {
            let stem = format!("empty_literal_{name}_{way}");
            assert_refused(&stem, &written(decls, &body, value), &[], &[MISMATCH]);
        }
    }
}

/// The places that the old help named: each one prints an element of a list that began as `[]`.
#[test]
fn a_declared_place_prints_an_element_of_the_list() {
    let list = "let mut v: array<i64> = @;\nv.push(3);\n";
    for (name, decls, body) in [
        ("binding", "", "let n: i64 = v[0];\nprint(n);"),
        (
            "parameter",
            "fn show(n: i64) -> i64 { print(n); return 0; }",
            "let q: i64 = show(v[0]);",
        ),
        (
            "place",
            "struct P { x: i64 }",
            "let p: P = P { x: v[0] };\nprint(p.x);",
        ),
        (
            "give",
            "fn give(v: array<i64>) -> i64 { return v[0]; }",
            "print(give(v));",
        ),
        ("cast", "", "print(v[0] as i64);"),
    ] {
        assert_prints((name, "[]", LIST, decls, &format!("{list}{body}")), "3\n");
    }
}
