// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `value.method(..)` on a text, a list or a map means the method that an `impl` of the program
//! gives, also where std has a method of that name, and also where another file has the `impl`.
//! Each value is the one that release 0.10.6 gave, if the row says nothing else.
#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_build, assert_refused, check};

type Row = (&'static str, &'static str, i64);

/// The methods of an `impl` of the program. `mindc test` runs no `impl`.
// Mutant: a pass does not ask `impls` before it takes the function of std.
const OF_AN_IMPL: &[Row] = &[
    (
        "len_of_a_text",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for String { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let s: String = \"hello\"; return s.len(); }\n",
        77,
    ),
    (
        "len_of_the_small_type_name",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for string { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let s: string = \"hello\"; return s.len(); }\n",
        77,
    ),
    (
        "of_a_field_and_a_literal",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for String { fn len(self) -> i64 { return 77; } }\nstruct R { s: String }\n\
         fn score() -> i64 { let r = R { s: \"hello\" }; return r.s.len() + \"abc\".len(); }\n",
        154,
    ),
    (
        "slice_and_trim",
        "trait Cut {\n    fn slice(self, a: i64, b: i64) -> i64;\n    fn trim(self) -> i64;\n}\n\
         impl Cut for String {\n    \
         fn slice(self, a: i64, b: i64) -> i64 { return 40 + a + b; }\n    \
         fn trim(self) -> i64 { return 30; }\n}\n\
         fn score() -> i64 { let s: String = \"hello\"; return s.slice(1, 2) + s.trim(); }\n",
        73,
    ),
    (
        "a_text_as_the_result",
        "trait Name { fn trim(self) -> string }\n\
         impl Name for String { fn trim(self) -> string { return \"own\"; } }\n\
         fn score() -> i64 {\n    let s: String = \" a \";\n    \
         if s.trim() == \"own\" { return 42; }\n    return s.trim().len();\n}\n",
        42,
    ),
    // Release 0.10.6 gave 0: the length of a text that an own method of another name gives.
    (
        "the_length_of_the_text_of_an_own_name",
        "trait Loud { fn shout(self) -> string }\n\
         impl Loud for String { fn shout(self) -> string { return \"own\"; } }\n\
         fn score() -> i64 {\n    let s: String = \" a \";\n    \
         return s.shout().len() * 10 + s.shout().shout().len();\n}\n",
        33,
    ),
    // Release 0.10.6 gave 0 for the first number and stopped at the second one: it did not know
    // the type of the text that the method gives.
    (
        "a_method_on_the_text_that_the_method_gives",
        "trait Name { fn trim(self) -> string }\n\
         impl Name for String { fn trim(self) -> string { return \"own\"; } }\n\
         fn score() -> i64 {\n    let s: String = \" a \";\n    let t = s.trim();\n    \
         return s.trim().len() * 10 + t.trim().trim().get_byte(0) - 100;\n}\n",
        41,
    ),
    (
        "the_method_calls_std_by_name",
        "trait Size { fn len(self, k: i64) -> i64 }\n\
         impl Size for String { fn len(self, k: i64) -> i64 { return 77 + k; } }\n\
         fn score() -> i64 { let s: String = \"hello\"; return s.len(3); }\n",
        80,
    ),
    (
        "on_the_type_name",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for String { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let s: String = \"hello\"; return String.len(s); }\n",
        77,
    ),
    (
        "a_function_of_the_type_without_a_value",
        "trait Make { fn from_utf8_bytes(b: array<i64>) -> i64 }\n\
         impl Make for String { fn from_utf8_bytes(b: array<i64>) -> i64 { return 76 + b[0]; } }\n\
         fn score() -> i64 { let b: array<i64> = [1, 2]; return String.from_utf8_bytes(b); }\n",
        77,
    ),
    (
        "len_of_a_list",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for Vec { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let a: array<i64> = [1, 2]; return a.len(); }\n",
        77,
    ),
    (
        "a_float_beside_the_number_of_std",
        "trait At { fn get(self, x: f64) -> i64 }\n\
         impl At for Vec {\n    fn get(self, x: f64) -> i64 {\n        \
         if x > 1.0 { return 77; }\n        return 3;\n    }\n}\n\
         fn score() -> i64 { let v: Vec = vec_push(vec_new(), 9); return v.get(1.5); }\n",
        77,
    ),
    (
        "len_of_a_set",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for Map { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let s: set<i64> = {}; s.add(3); return s.len(); }\n",
        77,
    ),
    (
        "push_as_a_value",
        "trait P { fn push(self, x: i64) -> i64 }\n\
         impl P for Vec { fn push(self, x: i64) -> i64 { return 60 + x; } }\n\
         fn score() -> i64 {\n    let v: Vec = vec_push(vec_new(), 9);\n    \
         let r: i64 = v.push(4);\n    return r;\n}\n",
        64,
    ),
    (
        "length_of_a_list",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for Vec { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let a: array<i64> = [1, 2]; return a.length(); }\n",
        77,
    ),
    // The types of the module do not name these two values: std does not write what `trim` and
    // `split` give.
    (
        "len_of_the_result_of_std",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for String { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let s: String = \" a \"; let t = s.trim(); return t.len(); }\n",
        77,
    ),
    (
        "len_of_the_parts_of_a_text",
        "trait Size { fn len(self) -> i64 }\n\
         impl Size for Vec { fn len(self) -> i64 { return 77; } }\n\
         fn score() -> i64 { let s: String = \"a,b\"; let p = s.split(\",\"); return p.len(); }\n",
        77,
    ),
    // The result has the type that the `impl` declares, not the one of std.
    (
        "a_text_in_a_name",
        "trait Name { fn trim(self) -> string }\n\
         impl Name for String { fn trim(self) -> string { return \"own1\"; } }\n\
         fn score() -> i64 { let s: String = \" a \"; let t = s.trim(); return t.len() + 40; }\n",
        44,
    ),
    (
        "a_float_in_a_name",
        "trait L { fn len(self) -> f64 }\n\
         impl L for String { fn len(self) -> f64 { return 2.5; } }\n\
         fn score() -> i64 {\n    let s: String = \"hello\";\n    let x = s.len();\n    \
         if x > 2.0 { if x < 3.0 { return 42; } }\n    return 1;\n}\n",
        42,
    ),
    (
        "a_number_where_std_gives_a_list",
        "trait Cut { fn split(self, k: i64) -> i64 }\n\
         impl Cut for String { fn split(self, k: i64) -> i64 { return 60 + k; } }\n\
         fn score() -> i64 { let s: String = \"hello\"; let n = s.split(3); return n; }\n",
        63,
    ),
    // The statement drops the result: it is no new text.
    (
        "push_byte_as_a_statement",
        "trait P { fn push_byte(self, b: i64) -> String }\n\
         impl P for String { fn push_byte(self, b: i64) -> String { return \"xy\"; } }\n\
         fn score() -> i64 { let mut s: String = \"abc\"; s.push_byte(100); return s.len(); }\n",
        3,
    ),
    (
        "push_i64_as_a_statement_and_as_a_value",
        "trait P { fn push_i64(self, b: i64) -> i64 }\n\
         impl P for String { fn push_i64(self, b: i64) -> i64 { return b; } }\n\
         fn score() -> i64 {\n    let mut s: String = \"abc\";\n    s.push_i64(100);\n    \
         let r = s.push_i64(20);\n    return s.len() + r;\n}\n",
        23,
    ),
];

/// The `impl` stands in a file that `main` imports, or in one behind it.
const IN_ANOTHER_FILE: &[(&str, &str, &[(&str, &str)], i64)] = &[
    (
        "of_an_import",
        "import util;\nfn score() -> i64 { let s: String = \"hello\"; return s.len() + one(); }\n",
        &[(
            "util",
            "trait Size { fn len(self) -> i64 }\n\
             impl Size for String { fn len(self) -> i64 { return 77; } }\n\
             pub fn one() -> i64 { return 100; }\n",
        )],
        177,
    ),
    (
        "of_an_import_for_a_list",
        "import util;\nfn score() -> i64 { let a: array<i64> = [1, 2]; return a.len() + one(); }\n",
        &[(
            "util",
            "trait Size { fn len(self) -> i64 }\n\
             impl Size for Vec { fn len(self) -> i64 { return 77; } }\n\
             pub fn one() -> i64 { return 100; }\n",
        )],
        177,
    ),
    (
        "of_an_import_with_one_value_more",
        "import util;\nfn score() -> i64 { let s: String = \"hello\"; return s.len(3) + one(); }\n",
        &[(
            "util",
            "trait Size { fn len(self, k: i64) -> i64 }\n\
             impl Size for String { fn len(self, k: i64) -> i64 { return 77 + k; } }\n\
             pub fn one() -> i64 { return 100; }\n",
        )],
        180,
    ),
    (
        "of_a_file_behind_an_import",
        "import util;\nfn score() -> i64 { let s: String = \"hello\"; return s.len() + one(); }\n",
        &[
            (
                "util",
                "import deep;\npub fn one() -> i64 { return two(); }\n",
            ),
            (
                "deep",
                "trait Size { fn len(self) -> i64 }\n\
                 impl Size for String { fn len(self) -> i64 { return 77; } }\n\
                 pub fn two() -> i64 { let s: String = \"abc\"; return s.len() + 20; }\n",
            ),
        ],
        174,
    ),
];

/// What stays as std has it. On the records `Vec` and `Map` release 0.10.6 read the field `len` (6
/// and 7 in all). A statement that changes a written list stores the new one: 0.10.6 stored the
/// number of the `impl` and the program crashed.
const OF_STD: &[Row] = &[
    (
        "len_and_get_of_a_vec_record",
        "trait Size {\n    fn len(self) -> i64;\n    fn get(self, i: i64) -> i64;\n}\n\
         impl Size for Vec {\n    fn len(self) -> i64 { return 77; }\n    \
         fn get(self, i: i64) -> i64 { return 5 + i; }\n}\n\
         fn score() -> i64 {\n    let v: Vec = vec_push(vec_new(), 9);\n    \
         return v.len() + v.get(0);\n}\n",
        6,
    ),
    (
        "len_and_get_of_a_map_record",
        "trait Size {\n    fn len(self) -> i64;\n    fn get(self, i: i64) -> i64;\n}\n\
         impl Size for Map {\n    fn len(self) -> i64 { return 77; }\n    \
         fn get(self, i: i64) -> i64 { return 5 + i; }\n}\n\
         fn score() -> i64 {\n    let m: Map = map_insert(map_new(), 1, 9);\n    \
         return m.len() + m.get(1);\n}\n",
        7,
    ),
    (
        "push_on_a_written_list",
        "trait P { fn push(self, b: i64) -> i64 }\n\
         impl P for Vec { fn push(self, b: i64) -> i64 { return 7; } }\n\
         fn score() -> i64 {\n    let mut a: array<i64> = [1, 2];\n    a.push(5);\n    \
         return a.len() + a[2];\n}\n",
        8,
    ),
    (
        "insert_on_a_written_map",
        "trait P { fn insert(self, k: i64, v: i64) -> i64 }\n\
         impl P for Map { fn insert(self, k: i64, v: i64) -> i64 { return 7; } }\n\
         fn score() -> i64 {\n    let mut m: map<i64, i64> = {};\n    m.insert(1, 2);\n    \
         return m.len() + 40;\n}\n",
        41,
    ),
];

/// The method of an `impl` is the one that the call means, and no warning says that it is not.
#[test]
fn a_method_of_an_impl_stands_before_the_one_of_std() {
    for (case, src, want) in OF_AN_IMPL {
        assert_build(case, src, &[], *want);
        let (status, out) = check(case, src, &[]);
        assert_eq!(status, 0, "{case}: {out}");
        assert!(!out.contains("means the method of std"), "{case}: {out}");
    }
}

#[test]
fn an_impl_of_another_file_stands_before_std_too() {
    for (case, src, modules, want) in IN_ANOTHER_FILE {
        assert_build(case, src, modules, *want);
        let (status, out) = check(case, src, modules);
        assert_eq!(status, 0, "{case}: {out}");
    }
}

#[test]
fn the_field_len_and_a_statement_that_stores_stay_the_ones_of_std() {
    for (case, src, want) in OF_STD {
        assert_build(case, src, &[], *want);
    }
}

/// A function of the program that takes another number of values than std has no text to give
/// back: 3 in release 0.10.6.
#[test]
fn a_push_with_another_number_of_values_leaves_the_text() {
    let src = "fn string_push_byte(s: String, a: i64, b: i64) -> i64 { return 9; }\n\
               fn score() -> i64 {\n    let mut s: String = \"abc\";\n    \
               s.push_byte(100, 101);\n    return s.len();\n}\n";
    assert_build("another_number", src, &[], 3);
}

/// The control: without an `impl` the method is the one of std, also beside a function of the
/// program with its name.
#[test]
fn std_keeps_its_method_beside_a_function_that_no_impl_gives() {
    let src = "fn string_len(s: String) -> i64 { return 77; }\n\
               fn score() -> i64 { let s: String = \"hello\"; return s.len(); }\n";
    assert_build("no_impl", src, &[], 5);
}

/// The `impl` says itself which type it is for: `impl P for string` stays one for the texts of std
/// beside a type `String` of the program, and `impl P for String` is one for that type then.
// Mutant: the type is read off the name of the function, `string_len` for both.
#[test]
fn an_impl_is_for_the_type_that_it_names() {
    let families = [
        (["string", "String"], "let v: string = \"abc\";"),
        (["vec", "Vec"], "let v: array<i64> = [1, 2, 3];"),
        (
            ["map", "Map"],
            "let mut v: map<i64, i64> = {}; v.insert(1, 1); v.insert(2, 1); v.insert(3, 1);",
        ),
    ];
    for (names, real) in families {
        for (own, of) in [(1, 0), (0, 1), (0, 0), (1, 1)] {
            let (own, of) = (names[own], names[of]);
            // `string` is no name for a type of the program.
            if own == "string" {
                continue;
            }
            let want = if own == of { 3 } else { 77 };
            for (kind, method) in [
                ("value", "len(self) -> i64"),
                ("number", "len(k: i64) -> i64"),
            ] {
                let decl = format!("pub struct {own} {{ n: i64 }}\n");
                let block = format!(
                    "trait P {{ fn {method} }}\nimpl P for {of} {{ fn {method} {{ return 77; }} }}\n"
                );
                let score = format!("fn score() -> i64 {{ {real} return v.len(); }}\n");
                let stem = format!("own_{own}_impl_{of}_{kind}");
                let here = format!("{decl}{block}{score}");
                let far = format!("import util;\n{block}{score}");
                let both = format!("import util;\n{score}");
                let util = format!("{decl}{block}");
                // A trait of the file whose method a text does not have refuses the call.
                if own == of && real.contains("abc") {
                    for (place, main, util) in [("here", &here, ""), ("type_far", &far, &*decl)] {
                        let stem = format!("{stem}_{place}");
                        assert_refused(&stem, main, &[("util", util)], &["E2708"]);
                    }
                    continue;
                }
                assert_build(&format!("{stem}_here"), &here, &[], want);
                assert_build(&format!("{stem}_type_far"), &far, &[("util", &decl)], want);
                assert_build(&format!("{stem}_both_far"), &both, &[("util", &util)], want);
            }
        }
    }
}
