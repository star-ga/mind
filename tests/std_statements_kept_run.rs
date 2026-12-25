// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The statements of the appending functions of std that are NOT written as an assignment: each
//! changes the collection of its place all the same, in `mindc test` and as an executable.
//!
//! An argument or an index that may give the place another record, a part of a tuple, an element
//! of an element, a chain, a push inside of an argument, one in the range of a loop, and one to an
//! element of a fixed array where the lowering refuses its store.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test std_statements_kept_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both_true, assert_build, can_build};

const DECLS: &str = "struct Rec { s: String, m: Map, n: i64 }
struct Out { r: Rec, n: i64 }
struct G { a: array<String> }
struct C { n: i64 }
fn rec() -> Rec { return Rec { s: \"a\", m: map_new(), n: 0 } }
fn next(c: C) -> i64 { c.n = c.n + 1  return c.n - 1 }
fn pick(r: Rec) -> Rec { return r }
fn put(o: Rec) -> i64 { o.s = string_push_byte(o.s, 98)  return 99 }
fn putm(o: Rec) -> i64 { o.m = map_insert(o.m, 2, 7)  return 5 }
fn reset(o: Rec) -> i64 { o.s = \"zzzz\"  return 99 }
fn fill(g: G) -> i64 { g.a[0] = \"zzzz\"  return 99 }
fn id(n: i64) -> i64 { return n }
fn last(a: [String; 2]) { string_push_byte(a[0], 99) }
fn leave(a: [String; 2]) { string_push_byte(a[0], 99)
 return }
fn leave_name(s: String) { string_push_byte(s, 99)
 return }
";

/// The name of a form, its statements and the number that they return.
type Form = (&'static str, &'static str, i64);

/// The argument changes the record of the place: each program was right, and an assignment of
/// the result of the call would make it wrong.
const RIGHT: &[Form] = &[
    (
        "field_reset",
        "let o = rec()\n string_push_byte(o.s, reset(o))\n return string_len(o.s)",
        4,
    ),
    (
        "deep_reset",
        "let q = Out { r: rec(), n: 0 }\n string_push_i64(q.r.s, reset(q.r))\n return string_len(q.r.s)",
        4,
    ),
    (
        "method_reset",
        "let o = rec()\n o.s.push_byte(reset(o))\n return string_len(o.s)",
        4,
    ),
    (
        "element_fill",
        "let g = G { a: [\"ab\", \"x\"] }\n string_push_byte(g.a[0], fill(g))\n return string_len(g.a[0])",
        4,
    ),
    (
        "field_put",
        "let o = rec()\n string_push_byte(o.s, put(o))\n return string_get_byte(o.s, 1)",
        98,
    ),
    (
        "map_put",
        "let o = rec()\n map_insert(o.m, 1, putm(o))\n return map_get(o.m, 2)",
        7,
    ),
];

/// The statement is no assignment here and still changes the collection of the place, as each push
/// and insert does. A copy that was made before keeps its value.
const IN_PLACE: &[Form] = &[
    (
        "element_call_argument",
        "let c: C = C { n: 0 }\n let mut a: array<String> = [\"ab\", \"x\"]\n let t: String = string_slice(a[0], 0, 2)\n string_push_byte(a[0], next(c))\n return c.n * 100 + string_len(t) * 10 + string_len(a[0])",
        123,
    ),
    (
        "index_call",
        "let c: C = C { n: 0 }\n let mut a: array<String> = [\"ab\", \"x\"]\n string_push_byte(a[next(c)], 99)\n return c.n * 100 + string_len(a[0]) * 10 + string_len(a[1])",
        131,
    ),
    (
        "owner_call",
        "let r = rec()\n string_push_byte(pick(r).s, 7)\n return string_len(r.s)",
        2,
    ),
    (
        "field_block",
        "let o = rec()\n let mut n: i64 = 0\n string_push_byte(o.s, { n = n + 1\n 99 })\n return n * 10 + string_len(o.s)",
        12,
    ),
    (
        "variable_block",
        "let mut s: String = \"ab\"\n let mut n: i64 = 0\n string_push_byte(s, { n = n + 1\n 99 })\n return n * 10 + string_len(s)",
        13,
    ),
    (
        "element_order",
        "let mut a: array<String> = [\"ab\", \"x\"]\n let mut i: i64 = 0\n string_push_byte(a[i], { i = 1\n 99 })\n return string_len(a[0]) * 10 + string_len(a[1])",
        31,
    ),
    (
        "match_argument",
        "let o = rec()\n let mut n: i64 = 0\n string_push_byte(o.s, match n { 0 => { n = 1\n 99 } _ => 98 })\n return n * 10 + string_len(o.s)",
        12,
    ),
    (
        "push_inside",
        "let mut s: String = \"ab\"\n string_push_byte(s, { string_push_byte(s, 98)\n 99 })\n return string_len(s)",
        4,
    ),
    (
        "insert_inside",
        "let mut m: Map = map_new()\n map_insert(m, 1, { map_insert(m, 2, 7)\n 5 })\n return map_len(m)",
        2,
    ),
    (
        "tuple_part",
        "let t = (\"ab\", 1)\n string_push_byte(t.0, 99)\n return string_len(t.0)",
        3,
    ),
    (
        "chain",
        "let mut s: String = \"ab\"\n string_push_byte(string_push_byte(s, 98), 99)\n return string_len(s)",
        4,
    ),
    (
        "chain_map",
        "let mut m: Map = map_new()\n map_insert(map_insert(m, 1, 5), 2, 6)\n return map_len(m)",
        2,
    ),
    // The lowering refuses the store in a fixed array in each of these places (E6009, or an error
    // of the MLIR verifier), so no assignment is written.
    (
        "region_fixed_element",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n region { string_push_byte(a[0], 99) }\n return string_len(a[0])",
        3,
    ),
    (
        "fixed_block_value",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let v: i64 = { string_push_byte(a[0], 99)\n 5 }\n return v * 10 + string_len(a[0])",
        53,
    ),
    (
        "fixed_block",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n { string_push_byte(a[0], 99) }\n return string_len(a[0])",
        3,
    ),
    (
        "fixed_if_in_a_block",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let v: i64 = { if string_len(a[1]) > 0 { string_push_byte(a[0], 99) }\n 5 }\n return v * 10 + string_len(a[0])",
        53,
    ),
    (
        "fixed_argument",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let v: i64 = id({ string_push_byte(a[0], 99)\n 5 })\n return v * 10 + string_len(a[0])",
        53,
    ),
    (
        "fixed_operand",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let v: i64 = string_len(a[0]) + { string_push_byte(a[0], 99)\n 5 }\n return v * 10 + string_len(a[0])",
        73,
    ),
    (
        "fixed_condition",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let mut v: i64 = 0\n while { string_push_byte(a[0], 99)\n v < 5 } { v = v + 5 }\n return v * 10 + string_len(a[0])",
        54,
    ),
    (
        "fixed_tuple_let",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n let (v, w) = { string_push_byte(a[0], 99)\n (2, 3) }\n return (v + w) * 10 + string_len(a[0])",
        53,
    ),
    (
        "fixed_break",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n while true { string_push_byte(a[0], 99)\n break }\n return string_len(a[0])",
        3,
    ),
    (
        "fixed_last",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n last(a)\n return string_len(a[0])",
        3,
    ),
    (
        "fixed_continue",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n for i in 0..3 { if i == 1 { continue }\n string_push_byte(a[0], 99) }\n return string_len(a[0])",
        4,
    ),
    (
        "fixed_bare_return",
        "let mut a: [String; 2] = [\"ab\", \"x\"]\n leave(a)\n return string_len(a[0])",
        3,
    ),
    // A bare `return` behind the update of a variable had no value to give, and nothing was built.
    (
        "bare_return",
        "let mut s: String = \"ab\"\n leave_name(s)\n return string_len(s)",
        3,
    ),
    // The build reads this range again for each turn: an assignment would append three times.
    (
        "range_field",
        "let o = rec()\n let mut v: i64 = 0\n for i in 0..{ string_push_byte(o.s, 99)\n 2 } { v = v + 1 }\n return v * 10 + string_len(o.s)",
        22,
    ),
];

/// `score()` is 1 when the statements give `want`.
fn program(decls: &str, body: &str, want: i64) -> String {
    format!(
        "{decls}fn form() -> i64 {{\n    {body}\n}}\nfn score() -> i64 {{\n    \
         if form() == {want} {{ return 1 }}\n    return 0\n}}\n"
    )
}

fn assert_right(name: &str, decls: &str, body: &str, want: i64, modules: Modules) {
    let main = program(decls, body, want);
    assert_both_true(&format!("std_statement_kept_{name}"), &main, modules);
}

fn assert_forms(forms: &[Form]) {
    for (name, body, want) in forms {
        assert_right(name, DECLS, body, *want, &[]);
    }
}

/// An element of an element grows too, and a copy of it does not.
#[test]
fn an_element_of_an_element_grows() {
    let body = "let mut a: array<array<String>> = [[\"ab\"], [\"x\"]]\n \
                let t: String = string_slice(a[0][0], 0, 2)\n string_push_byte(a[0][0], 99)\n \
                return string_len(t) * 10 + string_len(a[0][0])";
    assert_right("nested_element", DECLS, body, 23, &[]);
}

#[test]
fn a_right_program_stays_right() {
    assert_forms(RIGHT);
}

#[test]
fn a_statement_that_may_not_be_an_assignment_changes_the_place() {
    assert_forms(IN_PLACE);
}

/// A function of the program with the name of one of std: its result is no new value of the place.
#[test]
fn a_function_of_the_program_stays_a_call() {
    let own = "fn string_push_byte(t: T, b: i64) -> T { t.n = t.n + b  return T { n: 9 } }\n\
               fn map_insert(t: T, k: i64, v: i64) -> T { t.n = t.n + k * v  return T { n: 9 } }\n";
    let body = "let mut t = T { n: 1 }\n string_push_byte(t, 2)\n map_insert(t, 2, 3)\n return t.n";
    let plain = format!("struct T {{ n: i64 }}\n{own}");
    assert_right("own", &plain, body, 9, &[]);
    let own = own.replace("fn ", "pub fn ");
    let module = format!("struct T {{ n: i64 }}\nmodule q {{\n{own}}}\n");
    assert_right("own_module", &module, body, 9, &[]);

    let string = "fn string_push_byte(s: String, b: i64) -> String { return \"zzzzz\" }\n";
    let body = "let mut s: String = \"ab\"\n string_push_byte(s, 2)\n return string_len(s)";
    assert_right("own_string", string, body, 2, &[]);

    let lib: Modules = &[(
        "lib_a",
        "pub fn string_push_str(s: String, t: String) -> String { return \"zzzzz\" }\n",
    )];
    let body =
        "let mut s: String = \"ab\"\n lib_a.string_push_str(s, \"c\")\n return string_len(s)";
    assert_right("own_import", "import lib_a\n", body, 2, lib);
}

/// The program declares the symbol itself, with addresses: nothing is assigned to one.
#[test]
fn a_function_of_an_extern_block_stays_a_call() {
    let decls = "extern \"C\" { fn string_push_byte(s: i64, b: i64) -> i64; }\n";
    let body = "let mut s: String = \"ab\"\n let mut h: i64 = s as i64\n let k: i64 = h\n \
         string_push_byte(h, 99)\n if h == k { return 1 }\n return 0";
    let main = program(decls, body, 1);
    assert_build("std_statement_extern", &main, &[], 1);

    // A method of a map means the one of std, which changes the map itself.
    let decls = "import std.map\nstruct Bag { m: Map, n: i64 }\n\
         extern \"C\" { fn map_insert(m: i64, k: i64, v: i64) -> i64; }\n";
    let body = "let b = Bag { m: map_new(), n: 0 }\n b.m.insert(1, 5)\n return map_len(b.m)";
    let main = program(decls, body, 1);
    assert_build("std_statement_extern_insert", &main, &[], 1);
}

/// The functions of a library, called from outside: `--emit-shared` of one file, and the `cdylib`
/// of a project with a second module, whose import scope names no module of std.
#[test]
fn a_library_keeps_an_append_too() {
    if !can_build() {
        return;
    }
    let mindc = common::require_mindc();
    let scratch = tempfile::tempdir().expect("a scratch folder");
    let forms: &[(&str, &str, i64)] = &[
        ("name", "string_push_byte(s, 99)\n return string_len(s)", 3),
        ("method", "s.push_byte(99)\n return string_len(s)", 3),
        (
            "field",
            "let o = Rec { s: s, n: 0 }\n string_push_str(o.s, \"cd\")\n return string_len(o.s)",
            4,
        ),
        (
            "map",
            "let mut m: Map = map_new()\n map_insert(m, 1, 5)\n return map_len(m)",
            1,
        ),
        (
            "vec",
            "let v: Vec = vec_new()\n vec_push(v, 5)\n return vec_len(v)",
            1,
        ),
    ];
    let project: &[(&str, &str, i64)] = &[
        // The function of the module that the file imports gives a new value: nothing is written.
        ("own", "string_push_i64(s, 7)\n return string_len(s)", 2),
        // An insert beside a call of std that gets a record. In one file `b.m` has no known type.
        (
            "beside",
            "let b = Bag { m: map_new(), n: 0 }\n let v: Vec = vec_new()\n vec_push(v, 5)\n \
             b.m.insert(1, vec_len(v))\n return map_len(b.m) * 10 + map_get(b.m, 1)",
            11,
        ),
    ];
    let lib = "pub fn string_push_i64(s: String, n: i64) -> String { return \"zzzzz\" }\n";
    for (stem, import, own) in [
        ("file", "", &[][..]),
        ("project", "import lib_a\n", project),
    ] {
        let dir = scratch.path().join(stem);
        std::fs::create_dir_all(&dir).expect("a folder for the library");
        let std = "import std.string\nimport std.map\nimport std.vec\n";
        let mut source = format!(
            "{std}{import}struct Rec {{ s: String, n: i64 }}\nstruct Bag {{ m: Map, n: i64 }}\n"
        );
        for (name, body, _) in forms.iter().chain(own) {
            source.push_str(&format!(
                "pub fn form_{name}() -> i64 {{ let mut s: String = \"ab\"\n {body} }}\n"
            ));
        }
        std::fs::write(dir.join("main.mind"), &source).expect("write the library");
        let library = dir.join("form.so");
        let mut command = std::process::Command::new(&mindc);
        command.current_dir(&dir);
        if !own.is_empty() {
            let names = forms
                .iter()
                .chain(own)
                .map(|(name, ..)| format!("\"form_{name}\""));
            let manifest = format!(
                "[package]\nname = \"form\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n\
                 output = \"form\"\n\n[targets.cpu]\nbackend = \"cpu\"\n\n[exports]\nc_abi = [{}]\n",
                names.collect::<Vec<_>>().join(", ")
            );
            std::fs::write(dir.join("Mind.toml"), manifest).expect("write the manifest");
            std::fs::write(dir.join("lib_a.mind"), lib).expect("write the module");
            command.args([
                "build",
                "--backend=mlir",
                "--emit",
                "cdylib",
                "--no-cache",
                "--out",
            ]);
        } else {
            command.args(["main.mind", "--emit-shared"]);
        }
        let out = command.arg(&library).output().expect("run mindc");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{stem}: no library:\n{source}\n{log}");
        // SAFETY: each symbol is a function of `source`, without a parameter and with an i64.
        unsafe {
            let library = libloading::Library::new(&library).expect("load the library");
            for (name, _, want) in forms.iter().chain(own) {
                let symbol = format!("form_{name}");
                let form: libloading::Symbol<unsafe extern "C" fn() -> i64> =
                    library.get(symbol.as_bytes()).expect("a function");
                assert_eq!(form(), *want, "{stem} {name}");
            }
        }
    }
}
