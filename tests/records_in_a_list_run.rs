// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list, a map, an `Option` or a list of lists of one record type is no value of the type with
//! another record in it: the reader takes the field of another place. The names in the text are the
//! two types. Two records with the same fields in the same order are read rightly, so a list of one
//! of them gets a warning where the other one is declared.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "records_in_a_list_run/far.rs"]
mod far;
#[path = "records_in_a_list_run/hidden.rs"]
mod hidden;
#[path = "records_in_a_list_run/open_lists.rs"]
mod open_lists;

use common::project_parity::{
    Modules, assert_build, assert_refused, assert_wrong_layout, assert_wrong_program, check,
};

/// `Bar` has the fields of `Foo` at other places, and `Same` has them at the same ones.
const DECLS: &str = "struct Foo { a: i64, b: i64 }\nstruct Bar { b: i64, c: i64, a: i64 }\n\
    struct Same { a: i64, b: i64 }\nfn one(r: Foo) -> i64 { return r.a; }\n";

/// `(name, type with REC, value with LIT, the field a of the record in v)`.
const HOLDERS: &[(&str, &str, &str, &str)] = &[
    (
        "list",
        "array<REC>",
        "[LIT]",
        "let r: Foo = v[0]; return r.a;",
    ),
    ("vec", "Vec<REC>", "[LIT]", "let r: Foo = v[0]; return r.a;"),
    (
        "map",
        "map<i64, REC>",
        "{1: LIT}",
        "let r: Foo = v.get(1); return r.a;",
    ),
    (
        "option",
        "Option<REC>",
        "Some(LIT)",
        "return match v { Some(r) => one(r), None => 0 };",
    ),
    (
        "nested",
        "array<array<REC>>",
        "[[LIT]]",
        "let w: array<Foo> = v[0]; let r: Foo = w[0]; return r.a;",
    ),
];

/// `(name, declarations, statements)`: `HOLD` is the holder of `Foo`, `v` the value that is given,
/// `READ` a function that gives the field.
const PLACES: &[(&str, &str, &str)] = &[
    ("argument", "", "return read(v);"),
    ("let", "", "let w: HOLD = v; return read(w);"),
    (
        "field",
        "struct Box { all: HOLD }\n",
        "let b: Box = Box { all: v }; return read(b.all);",
    ),
    (
        "element",
        "",
        "let all: array<HOLD> = [v]; let w: HOLD = all[0]; return read(w);",
    ),
    (
        "push",
        "",
        "let mut all: array<HOLD> = []; all.push(v); let w: HOLD = all[0]; return read(w);",
    ),
    (
        "alias",
        "type Held = HOLD;\nfn through(v: Held) -> i64 { return read(v); }\n",
        "return through(v);",
    ),
];

fn literal(record: &str) -> &'static str {
    match record {
        "Bar" => "Bar { b: 1, c: 2, a: 3 }",
        "Same" => "Same { a: 3, b: 4 }",
        _ => "Foo { a: 3, b: 4 }",
    }
}

/// The program that gives a holder of `record` to the place.
fn program(holder: &(&str, &str, &str, &str), place: (&str, &str), record: &str) -> String {
    let (_, ty, value, read) = holder;
    let (wanted, given) = (ty.replace("REC", "Foo"), ty.replace("REC", record));
    let value = value.replace("LIT", literal(record));
    let [decls, body] = [place.0, place.1].map(|text| text.replace("HOLD", &wanted));
    format!(
        "{DECLS}fn read(v: {wanted}) -> i64 {{ {read} }}\n{decls}\
         fn score() -> i64 {{ let v: {given} = {value}; {body} }}\n"
    )
}

/// The program is refused, and the text names both types.
fn assert_named(name: &str, program: &str, modules: Modules, types: [&str; 3]) {
    let (status, log) = check(&format!("{name}_check"), program, modules);
    assert_eq!(status, 1, "{name}:\n{log}");
    for ty in types {
        assert!(log.contains(ty), "{name}: {ty}\n{log}");
    }
    // `mindc test` runs no map.
    match program.contains("map<") {
        true => assert_wrong_program(name, program, modules, "E2001"),
        false => assert_wrong_layout(name, program, modules, 3),
    }
}

/// The program builds to `value`; `later`: with the warning.
fn assert_right(name: &str, program: &str, modules: Modules, value: i64, later: bool) {
    let (status, log) = check(&format!("{name}_check"), program, modules);
    assert_eq!(status, 0, "{name}:\n{log}");
    let warned = log.contains("refused from 0.11 on");
    assert_eq!(warned, later, "{name}:\n{log}");
    assert_build(name, program, modules, value);
}

#[test]
fn a_holder_of_another_record_is_refused_at_each_place() {
    for holder in HOLDERS {
        for (place, decls, body) in PLACES {
            let name = format!("held_{}_{place}", holder.0);
            let wrong = program(holder, (decls, body), "Bar");
            assert_named(&name, &wrong, &[], ["Foo", "Bar", "`Foo.a`"]);
        }
    }
}

#[test]
fn a_holder_of_the_record_or_of_one_with_its_layout_builds() {
    for holder in HOLDERS {
        for (place, decls, body) in &PLACES[..3] {
            for (record, later) in [("Foo", false), ("Same", true)] {
                let name = format!("held_{}_{place}_{record}", holder.0);
                let right = program(holder, (decls, body), record);
                if holder.0 != "vec" {
                    assert_right(&name, &right, &[], 3, later);
                    continue;
                }
                // Release 0.10.8 read an element of a `Vec` parameter with `vec_get` and not with
                // an index, and so does each build.
                assert_refused(&name, &right, &[], &["missing type information"]);
                let read = right.replace("Foo = v[0]", "Foo = vec_get(v, 0) as Foo");
                let read = format!("import std.vec;\n{read}");
                assert_right(&format!("{name}_get"), &read, &[], 3, later);
            }
        }
    }
}

#[test]
fn a_result_and_a_store_take_only_that_record() {
    let result = |record: &str| {
        format!(
            "{DECLS}fn mk() -> array<Foo> {{ let v: array<{record}> = [{}]; return v; }}\n\
             fn score() -> i64 {{ let v: array<Foo> = mk(); let r: Foo = v[0]; return r.a; }}\n",
            literal(record)
        )
    };
    assert_named("held_result", &result("Bar"), &[], ["Foo", "Bar", ".a`"]);
    assert_right("held_result_right", &result("Foo"), &[], 3, false);
    for (name, store) in [
        ("push", "v.push(LIT); let r: Foo = v[1]; return r.a;"),
        ("store", "v[0] = LIT; let r: Foo = v[0]; return r.a;"),
    ] {
        let store = |record: &str| {
            let store = store.replace("LIT", literal(record));
            format!(
                "{DECLS}fn score() -> i64 {{ let mut v: array<Foo> = [Foo {{ a: 9, b: 9 }}]; {store} }}\n"
            )
        };
        assert_named(
            &format!("held_{name}_record"),
            &store("Bar"),
            &[],
            ["Foo", "Bar", ".a`"],
        );
        assert_right(&format!("held_{name}_right"), &store("Foo"), &[], 3, false);
    }
    let insert = |record: &str| {
        format!(
            "{DECLS}fn score() -> i64 {{ let mut m: map<i64, Foo> = {{}}; m.insert(1, {}); \
             let r: Foo = m.get(1); return r.a; }}\n",
            literal(record)
        )
    };
    assert_named("held_insert", &insert("Bar"), &[], ["Foo", "Bar", ".a`"]);
    assert_right("held_insert_right", &insert("Foo"), &[], 3, false);
}

/// The type and an alias of it come from another module.
const BASE: &[(&str, &str)] = &[(
    "base",
    "pub struct Foo { pub a: i64, pub b: i64 }\npub type Held = Foo;\n\
     pub fn read(v: array<Foo>) -> i64 { let r: Foo = v[0]; return r.a; }\n\
     pub fn hand_on(v: array<Foo>) -> i64 { return read(v); }\n",
)];

#[test]
fn a_holder_of_another_record_is_refused_through_a_module() {
    let bar = "struct Bar { b: i64, c: i64, a: i64 }\n";
    let wrong = "let v: array<Bar> = [Bar { b: 1, c: 2, a: 3 }];";
    let right = "let v: array<base.Foo> = [base.Foo { a: 3, b: 4 }];";
    for (name, call) in [
        ("call", "return base.read(v);"),
        ("call_of_a_call", "return base.hand_on(v);"),
        ("alias", "let w: array<base.Held> = v; return base.read(w);"),
    ] {
        let program = |v: &str| format!("import base;\n{bar}fn score() -> i64 {{ {v} {call} }}\n");
        assert_named(
            &format!("held_far_{name}"),
            &program(wrong),
            BASE,
            ["Foo", "Bar", ".a`"],
        );
        assert_right(
            &format!("held_far_{name}_right"),
            &program(right),
            BASE,
            3,
            false,
        );
    }
}
