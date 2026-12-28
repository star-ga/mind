// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The written name of an argument, `name = value`: it is what the parser reads and no word of a
//! comment, and for a method it is the name of a parameter of the method that the type of the
//! receiver has, in this file or in another one.
//!
//! Mutants, each one turns its test red: `parse_call_arg` that notes no name;
//! `argument_names::method` that returns at once; `of_type` that asks `each_method`;
//! `each_method` without the methods of the other files; `far` that finds nothing.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused, test_refused, tested};

fn main_of(head: &str, body: &str) -> String {
    format!("{head}fn main() -> i64 {{ {body} return 0; }}\n")
}

const F: &str = "fn f(a: i64, b: i64) -> i64 { return a * 10 + b; }\n";
const FAR_F: Files = &[(
    "other",
    "pub fn f(a: i64, b: i64) -> i64 { return a * 10 + b; }\n",
)];
const NOT_NAMED: &str = "stands where";

#[test]
fn a_comment_before_an_argument_gives_no_name() {
    let ends = [
        "low =",
        "gr\u{f6}\u{df}e =",
        "2 + 2 =",
        "\u{e9}",
        "a == b =",
    ];
    let variant = "enum E { V(i64, i64), N }\n";
    let method =
        "struct P { x: i64 }\nfn p_f(p: P, a: i64, b: i64) -> i64 { return a * 10 + b; }\n";
    let read = "print(match s { E::V(p, q) => p * 10 + q, _ => 0 });";
    for (at, end) in ends.iter().enumerate() {
        let args = format!("\n 3, // {end}\n 4");
        let call = format!("print(f({args}));");
        gives(&format!("own_{at}"), &main_of(F, &call), &[], "34");
        let main = main_of("import other;\n", &call);
        gives(&format!("import_{at}"), &main, FAR_F, "34");
        let push =
            format!("let v = vec_new(); vec_push(\n v, // {end}\n 4); print(vec_get(v, 0));");
        gives(&format!("std_{at}"), &main_of("", &push), &[], "4");
        let made = format!("let s = E::V({args}); {read}");
        gives(
            &format!("variant_{at}"),
            &main_of(variant, &made),
            &[],
            "34",
        );
        let made = format!("let p = P {{ x: 1 }}; print(p.f({args}));");
        gives(&format!("method_{at}"), &main_of(method, &made), &[], "34");
    }
}

#[test]
fn a_name_is_read_also_where_a_comment_or_a_line_end_parts_it_from_its_value() {
    let call = |one: &str, two: &str| {
        main_of(
            F,
            &format!("print(f({one} = // first\n 3, {two} =\n (4)));"),
        )
    };
    gives("parted", &call("a", "b"), &[], "34");
    refused("parted_swapped", &call("b", "a"), &[], "E1107", NOT_NAMED);
    let inner = |one: &str, two: &str| {
        main_of(
            F,
            &format!("print(f(a = f({one} = 1, {two} = 2), b = -4));"),
        )
    };
    gives("inner", &inner("a", "b"), &[], "116");
    refused("inner_swapped", &inner("b", "a"), &[], "E1107", NOT_NAMED);
}

/// The method `put` of `record` with these parameters, which gives `a * 10 + b`.
fn put(record: &str, params: &str) -> String {
    let head = format!("fn put(s: {record}, {params}) -> i64");
    format!(
        "pub struct {record} {{ v: i64 }}\npub trait T{record} {{ {head}; }}\n\
         impl T{record} for {record} {{ {head} {{ return a * 10 + b; }} }}\n\
         pub fn make_{record}() -> {record} {{ return {record} {{ v: 0 }}; }}\n"
    )
}

/// The places of a receiver of the type `B`: what stands in front of `main`, and its body.
const PLACES: [(&str, &str, &str); 7] = [
    ("let", "", "let q = B { v: 0 }; print(q.put(ARGS));"),
    ("parens", "", "let q = B { v: 0 }; print((q).put(ARGS));"),
    ("literal", "", "print(B { v: 0 }.put(ARGS));"),
    ("call", "", "print(make_B().put(ARGS));"),
    (
        "parameter",
        "fn g(q: B) -> i64 { return q.put(ARGS); }\n",
        "print(g(B { v: 0 }));",
    ),
    (
        "field",
        "struct C { q: B }\n",
        "let c = C { q: B { v: 0 } }; print(c.q.put(ARGS));",
    ),
    (
        "inner",
        "",
        "let q = A { v: 0 }; if 1 == 1 { let q = B { v: 0 }; print(q.put(ARGS)); } print(q.v);",
    ),
];

#[test]
fn the_type_of_the_receiver_selects_the_method_whose_parameters_have_the_names() {
    let two = put("A", "a: i64, b: i64") + &put("B", "b: i64, a: i64");
    for (place, head, body) in PLACES {
        let with = |args: &str| {
            let head = format!("{two}{}", head.replace("ARGS", args));
            main_of(&head, &body.replace("ARGS", args))
        };
        let want = if place == "inner" { "21 0" } else { "21" };
        gives(&format!("{place}_right"), &with("b=1, a=2"), &[], want);
        gives(&format!("{place}_plain"), &with("1, 2"), &[], want);
        let row = format!("{place}_of_another");
        refused(&row, &with("a=1, b=2"), &[], "E1107", NOT_NAMED);
    }
    let typed = |args: &str| {
        main_of(
            &two,
            &format!("let q = B {{ v: 0 }}; print(B.put({args}));"),
        )
    };
    gives("by_type", &typed("s=q, b=1, a=2"), &[], "21");
    refused(
        "by_type_swapped",
        &typed("s=q, a=1, b=2"),
        &[],
        "E1107",
        NOT_NAMED,
    );
}

#[test]
fn a_method_of_another_file_has_the_names_of_its_parameters() {
    let (geo, far) = (put("P", "a: i64, b: i64"), put("Q", "b: i64, a: i64"));
    let plain = "pub struct P { v: i64 }\npub fn make_P() -> P { return P { v: 0 }; }\n\
                 pub fn p_put(p: P, a: i64, b: i64) -> i64 { return a * 10 + b; }\n";
    let listed = format!("export {{ make_P, P }}\n{geo}");
    let one = |body: &str| main_of("import geo;\n", body);
    for (row, text) in [("impl", &geo[..]), ("function", plain), ("listed", &listed)] {
        let files: Files = &[("geo", text)];
        for (at, call) in [
            "let p = geo.make_P(); print(p.put(ARGS));",
            "print(geo.make_P().put(ARGS));",
        ]
        .iter()
        .enumerate()
        {
            let with = |args: &str| one(&call.replace("ARGS", args));
            gives(&format!("far_{row}_{at}"), &with("a=1, b=2"), files, "12");
            let row = format!("far_{row}_{at}_swapped");
            refused(&row, &with("b=1, a=2"), files, "E1107", NOT_NAMED);
        }
    }
    let files: Files = &[("geo", &geo), ("far", &far)];
    let both = |p: &str, q: &str| {
        let body = format!(
            "let p = geo.make_P(); let q = far.make_Q(); print(p.put({p})); print(q.put({q}));"
        );
        main_of("import geo;\nimport far;\n", &body)
    };
    gives("far_two", &both("a=1, b=2", "b=1, a=2"), files, "12 21");
    let wrong = both("a=1, b=2", "a=1, b=2");
    refused("far_two_swapped", &wrong, files, "E1107", NOT_NAMED);
}

#[test]
fn a_method_of_std_has_no_names_also_beside_a_method_of_the_program() {
    let own = put("P", "a: i64, b: i64").replace("put", "insert");
    let map = |args: &str| {
        main_of(
            &own,
            &format!("let m = map_new(); m.insert({args}); print(m.len());"),
        )
    };
    refused(
        "std_beside_own",
        &map("a=1, b=7"),
        &[],
        "E1107",
        "have no names",
    );
    gives("std_plain", &map("1, 7"), &[], "1");
    let record = main_of(&own, "let p = P { v: 1 }; print(p.insert(a=1, b=7));");
    gives("own_insert", &record, &[], "17");
}

#[test]
fn a_test_run_reads_the_names_too() {
    let own = "struct P { v: i64 }\nfn p_put(p: P, a: i64, b: i64) -> i64 { return a * 10 + b; }\n\
               fn make() -> P { return P { v: 1 }; }\n";
    let far = own
        .replace("struct", "pub struct")
        .replace("fn ", "pub fn ");
    let files: Files = &[("geo", &far)];
    let rows: [(&str, &str, &str, &str, Files); 3] = [
        ("own_method", own, "make()", "p.put", &[]),
        ("far_method", "import geo;\n", "geo.make()", "p.put", files),
        (
            "far_function",
            "import geo;\n",
            "geo.make()",
            "geo.p_put",
            files,
        ),
    ];
    for (row, head, made, call, files) in rows {
        let first = if row == "far_function" { "p=p, " } else { "" };
        let with = |args: &str| {
            format!(
                "{head}#[test]\nfn names() {{ let p = {made}; assert {call}({first}{args}) == 12; }}\n"
            )
        };
        tested(&format!("test_{row}"), &with("a=1, // b =\n b=2"), files, 1);
        test_refused(
            &format!("test_{row}_swapped"),
            &with("b=1, a=2"),
            files,
            "E1107",
        );
    }
}
