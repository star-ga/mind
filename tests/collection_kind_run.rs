// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001: a map or a set is never made from a list, and a list never from a map or a set.
//!
//! The two are stored in different ways, so `let mut m: map<i64, i64> = array<i64>.new();` with
//! `m.insert(2, 4)` gave 70 where 41 is right, and a map with one entry had the length 0 as a list.
//! What gave the right value for each use stays: `{}` and `map<K, V>.new()` as an empty list, and
//! a set as a map and back, for a set is stored as a map.
//!
//! Mutants that turn these tests red, in `slice_abi/stored`: `other_kind` returns `None` (each
//! refusal), `kind` without `"set"` (the sets), `makes_list` returns false (the constructors) or
//! looks at the name only (the own function), an empty `MapLit` counts as a map (the empty lists).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test collection_kind_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_wrong_program, check};
use libmind::{parser, type_checker};

const DECLS: &str = "struct S { m: map<i64, i64>, v: array<i64>, s: set<i64> }
enum E { M(map<i64, i64>), V(array<i64>) }
fn of_map(m: map<i64, i64>) -> i64 { return m.length; }
fn of_list(v: array<i64>) -> i64 { return v.length; }
fn list() -> array<i64> { return [5, 6]; }
fn table() -> map<i64, i64> { return { 5: 6 }; }
fn same<T>(x: T) -> T { return x; }
";

/// The codes of the errors and warnings of `source`.
fn codes(source: &str) -> Vec<String> {
    let module = parser::parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    type_checker::check_module_types(&module, source, &Default::default())
        .into_iter()
        .map(|found| found.code.to_string())
        .collect()
}

/// The codes of a function with `body`, where `v`, `m` and `s` are a list, a map and a set.
fn body(body: &str) -> Vec<String> {
    codes(&format!(
        "{DECLS}fn f(v: array<i64>, m: map<i64, i64>, s: set<i64>) -> i64 {{\n{body}\nreturn 0;\n}}\n"
    ))
}

#[test]
fn a_list_is_no_map_and_no_set() {
    for value in [
        "array<i64>.new()",
        "[5, 6]",
        "[]",
        "v",
        "(v)",
        "list()",
        "same(v)",
    ] {
        for place in [
            "let a: map<i64, i64> = @;",
            "let mut a: map<i64, i64> = {}; a = @;",
            "let n: i64 = of_map(@);",
            "let r = S { m: @, v: [1], s: {} };",
            "let e = E::M(@);",
            "let a: array<map<i64, i64>> = [@];",
            "let o: Option<map<i64, i64>> = Some(@);",
            "let a: set<i64> = @;",
        ] {
            let source = place.replace('@', value);
            assert_eq!(body(&source), ["E2001"], "{source}");
        }
    }
    let branch = "let a: map<i64, i64> = if v.length > 1 { m } else { v };";
    assert_eq!(body(branch), ["E2001"], "{branch}");
    for tail in ["return v;", "v", "return array<i64>.new();"] {
        let source = format!("fn g(v: array<i64>) -> map<i64, i64> {{ {tail} }}\n");
        assert_eq!(codes(&source), ["E2001"], "{source}");
    }
    let constant = "const M: map<i64, i64> = [5, 6];\n";
    assert!(codes(constant).contains(&"E2001".to_string()), "{constant}");
    // A field that is assigned has a rule of its own.
    let field = "let mut r = S { m: {}, v: [1], s: {} }; r.m = v;";
    assert_eq!(body(field), ["E2034"], "{field}");
}

#[test]
fn a_map_and_a_set_are_no_list() {
    for value in ["m", "(m)", "table()", "s"] {
        for place in [
            "let a: array<i64> = @;",
            "let mut a: array<i64> = [1]; a = @;",
            "let n: i64 = of_list(@);",
            "let r = S { m: {}, v: @, s: {} };",
            "let e = E::V(@);",
        ] {
            let source = place.replace('@', value);
            // An assignment to a list is refused by the rule on list handles (E2032) too.
            let got = body(&source);
            let known = |code: &String| code == "E2001" || code == "E2032";
            assert!(
                !got.is_empty() && got.iter().all(known),
                "{source}: {got:?}"
            );
        }
    }
    for source in [
        "let a: array<i64> = m;",
        "let a: array<i64> = s;",
        "let a: array<i64> = { 5: 6 };",
        "let a: array<i64> = { 5, 6 };",
        "let r = S { m: {}, v: { 5: 6 }, s: {} };",
    ] {
        assert_eq!(body(source), ["E2001"], "{source}");
    }
}

#[test]
fn a_place_of_the_same_kind_and_an_unknown_type_are_no_fault() {
    for source in [
        "let a: map<i64, i64> = m;",
        "let a: map<i64, i64> = {};",
        "let a: map<i64, i64> = map<i64, i64>.new();",
        "let a: map<i64, i64> = s;",
        "let a: set<i64> = m;",
        "let a: set<i64> = {};",
        "let a: set<i64> = set<i64>.new();",
        "let a: array<i64> = v;",
        "let a: array<i64> = [];",
        "let a: array<i64> = {};",
        "let a: array<i64> = map<i64, i64>.new();",
        "let r = S { m: s, v: {}, s: m };",
        "let a: [i64; 2] = [5, 6];",
        "let a: Vec<i64> = v;",
        "let a: map<i64, i64> = same(m);",
        "for x in v { let a: map<i64, i64> = m; }",
    ] {
        assert_eq!(body(source), [""; 0], "{source}");
    }
    // The own function of the program decides, not its name.
    let own = "fn vec_new() -> map<i64, i64> { return {}; }\n\
               fn g() -> i64 { let m: map<i64, i64> = array<i64>.new(); return m.length; }\n";
    assert_eq!(codes(own), [""; 0], "{own}");
}

/// Every engine refuses the programs that gave a wrong value, and the message names the way.
#[test]
fn no_engine_runs_a_map_made_from_a_list() {
    let used = "m.insert(2, 4);\nreturn m.get(2) * 10 + m.length;";
    let list = "write `[]` and `push` each entry";
    let map = "write `{}` and `insert` each entry";
    let set = "write `{}` and `add` each entry";
    for (name, decls, start, way) in [
        (
            "let",
            "",
            format!("let mut m: map<i64, i64> = array<i64>.new();\n{used}"),
            map,
        ),
        (
            "assign",
            "",
            format!("let mut m: map<i64, i64> = {{}};\nm = array<i64>.new();\n{used}"),
            map,
        ),
        (
            "argument",
            "fn f(m: map<i64, i64>) -> i64 { return m.length; }",
            "let v: array<i64> = [5, 6];\nreturn f(v);".to_string(),
            map,
        ),
        (
            "field",
            "struct S { m: map<i64, i64> }",
            "let s: S = S { m: array<i64>.new() };\nreturn s.m.length;".to_string(),
            map,
        ),
        (
            "result",
            "fn f() -> map<i64, i64> { return array<i64>.new(); }",
            format!("let mut m: map<i64, i64> = f();\n{used}"),
            map,
        ),
        (
            "set",
            "",
            "let mut s: set<i64> = array<i64>.new();\ns.add(9);\nreturn s.length;".to_string(),
            set,
        ),
        (
            "list",
            "",
            "let m: map<i64, i64> = { 5: 6 };\nlet v: array<i64> = m;\nreturn v.length;"
                .to_string(),
            list,
        ),
    ] {
        let main = format!("{decls}\nfn score() -> i64 {{\n{start}\n}}\n");
        let stem = format!("collection_kind_{name}");
        assert_wrong_program(&stem, &main, &[], "E2001");
        let (_, log) = check(&stem, &main, &[]);
        assert!(
            log.contains(way),
            "{stem}: the message names the way\n{log}"
        );
    }
}

/// These programs gave the right value before, and so did the forms that the messages name.
#[test]
fn what_gives_the_right_value_still_builds() {
    let used = "v.push(3);\nv.push(4);\nv.push(5);\nv.push(6);\nv.push(7);\nv.set(0, 9);\nv[1] = 8;\n\
                let mut t: i64 = 0;\nfor x in v { t = t + x; }\n\
                return t + v.length + v.pop() + v.length;";
    for (way, value) in [
        ("literal", "[]"),
        ("braces", "{}"),
        ("map", "map<i64, i64>.new()"),
        ("set", "set<i64>.new()"),
    ] {
        let main = format!("fn score() -> i64 {{\nlet mut v: array<i64> = {value};\n{used}\n}}\n");
        assert_build(&format!("collection_kind_list_{way}"), &main, &[], 51);
    }
    for (name, start, want) in [
        (
            "map",
            "let mut m: map<i64, i64> = {};\nm.insert(2, 4);\nreturn m.get(2) * 10 + m.length;",
            41,
        ),
        (
            "map_of_set",
            "let m: map<i64, i64> = { 3, 7 };\nreturn m.length * 10 + m.get(3);",
            21,
        ),
        (
            "set_of_map",
            "let m: map<i64, i64> = { 3: 4 };\nlet mut s: set<i64> = m;\ns.add(9);\n\
             if s.contains(3) { return s.length; }\nreturn 0;",
            2,
        ),
        (
            "map_of_keys",
            "let v: array<i64> = [5, 6];\nlet mut m: map<i64, i64> = {};\n\
             for x in v { m.insert(x, 1); }\nreturn m.length * 10 + m.get(6);",
            21,
        ),
        (
            "keys_of_map",
            "let m: map<i64, i64> = { 5: 6 };\nlet mut v: array<i64> = [];\n\
             for k in m { v.push(k); }\nreturn v[0] * 10 + v.length;",
            51,
        ),
    ] {
        let main = format!("fn score() -> i64 {{\n{start}\n}}\n");
        assert_build(&format!("collection_kind_{name}"), &main, &[], want);
    }
}
