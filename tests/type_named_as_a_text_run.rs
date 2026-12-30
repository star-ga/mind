// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type of the program with the name `String`, `map` or `array`, beside a text, a map or a list
//! of std: each value has the methods of its own type. Where the build can not tell a text from a
//! value of such a type, it refuses the call with its place, and a type named `string` at once.
#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, eval_passes};

/// `string` is the word of the texts, so no type of the program takes it: a method of such a value
/// read a text, and a text beside it was read as such a value.
// Mutant: `string` is not in the list of `decl_names`.
#[test]
fn a_type_named_string_is_refused_where_it_is_declared() {
    let method = "fn string_len(q: string) -> i64 { return 77; }\n";
    for (stem, decl, kind) in [
        ("struct", "struct string { a: i64 }\n", "struct"),
        ("enum", "enum string { A, B }\n", "enum"),
    ] {
        let main = format!("{decl}{method}fn score() -> i64 {{ return 1; }}\n");
        let words = format!("give the {kind} another name");
        assert_refused(&format!("string_{stem}"), &main, &[], &["E2001", &words]);
        let far = "import util;\nfn score() -> i64 { let s: string = \"abc\"; return s.len(); }\n";
        assert_refused(
            &format!("string_{stem}_far"),
            far,
            &[("util", decl)],
            &[&words],
        );
    }
}

/// An enum named `String` keeps its methods, and the texts beside it theirs.
#[test]
fn an_enum_named_string_with_a_capital_letter_is_no_text() {
    let own = "enum String { A, B }\nfn string_len(q: String) -> i64 { return 77; }\n\
               fn score() -> i64 { let q: String = String::A; return q.len(); }\n";
    assert_build("capital_own", own, &[], 77);
    let text = "import util;\nfn n(s: String) -> i64 { return s.len(); }\n\
                fn score() -> i64 { return n(\"abc\"); }\n";
    let util = "enum String { A, B }\npub fn five() -> i64 { return 5; }\n";
    assert_build("capital_far_text", text, &[("util", util)], 3);
}

// Mutant: a value of `map<K, V>` or `array<T>` asks whether the program has a type of that name.
#[test]
fn a_real_map_and_a_real_list_take_the_impl_for_the_type_of_std() {
    let map = "let mut m: map<i64, i64> = {}; m.insert(1, 2);";
    let list = "let a: array<i64> = [1, 2];";
    for (own, of, real, read) in [
        ("map", "Map", map, "m.len()"),
        ("array", "Vec", list, "a.len()"),
        ("array", "vec", list, "a.len()"),
    ] {
        let decl = format!("pub struct {own} {{ n: i64 }}\n");
        let block = format!(
            "trait P {{ fn len(self) -> i64 }}\n\
             impl P for {of} {{ fn len(self) -> i64 {{ return 77; }} }}\n"
        );
        let score = format!("fn score() -> i64 {{ {real} return {read}; }}\n");
        assert_build(
            &format!("own_{own}_for_{of}"),
            &format!("{decl}{block}{score}"),
            &[],
            77,
        );
        let far = format!("import util;\n{block}{score}");
        assert_build(&format!("far_{own}_for_{of}"), &far, &[("util", &decl)], 77);
    }
}

/// A name that std does not have is the method of the program, beside a type `String` too.
#[test]
fn a_method_with_a_name_of_its_own_stays() {
    let main = "trait P { fn shout(self) -> i64 }\n\
                impl P for string { fn shout(self) -> i64 { return 9; } }\n\
                pub struct String { n: i64 }\n\
                fn score() -> i64 { let v = \"abc\"; return v.shout(); }\n";
    assert_build("own_name", main, &[], 9);
}

/// A text beside a `struct String` of the program has the methods of std, and a value of the struct
/// its own. Release 0.10.6 ran the own function on the text and gave an address, or 77.
// Mutant: `text_word` gives `String` beside a struct of that name.
#[test]
fn a_text_beside_a_struct_named_string_keeps_the_methods_of_std() {
    let own = "struct String { a: i64 }\nfn string_len(q: String) -> i64 { return 77 + q.a; }\n\
               struct H { s: string, q: String }\nfn n(s: string) -> i64 { return s.len(); }\n\
               fn mk() -> string { return \"abc\"; }\n";
    for (stem, body, expected) in [
        ("written", "let s: string = \"abc\"; return s.len();", 3),
        ("bound", "let s = \"abc\"; return s.len();", 3),
        ("literal", "return \"abc\".len();", 3),
        ("parameter", "return n(\"abc\");", 3),
        ("result", "let s = mk(); return s.len() + mk().len();", 6),
        ("own", "let q = String { a: 1 }; return q.len();", 78),
        (
            "both",
            "let q = String { a: 0 }; let s = \"abc\"; return q.len() - s.len();",
            74,
        ),
        (
            "field",
            "let h = H { s: \"abc\", q: String { a: 1 } }; return h.s.len() + h.q.len();",
            81,
        ),
        (
            "elements",
            "let v: array<string> = [\"a\", \"bc\"]; let mut t = 0; for s in v { t = t + s.len(); } return t;",
            3,
        ),
    ] {
        let main = format!("{own}fn score() -> i64 {{ {body} }}\n");
        assert_both(&format!("beside_struct_{stem}"), &main, &[], expected);
    }
    let util = "struct String { n: i64 }\ntrait P { fn len(self) -> i64 }\n\
                impl P for String { fn len(self) -> i64 { return 77; } }\n\
                pub fn v() -> i64 { let q = String { n: 1 }; return q.len(); }\n";
    let main = "import util;\nfn score() -> i64 { let r = \"abc\"; return r.len() + util.v(); }\n";
    assert_build("beside_private_struct", main, &[("util", util)], 80);
}

/// An `impl` for the text of std is there for a text, also beside such a struct. The record of std
/// written again is the text itself, and an `impl` for it is one for the text.
#[test]
fn an_impl_for_the_text_reaches_a_text_beside_such_a_struct() {
    let block = "trait P { fn len(self) -> i64 }\n";
    let text = format!(
        "{block}impl P for string {{ fn len(self) -> i64 {{ return 77; }} }}\n\
         pub struct String {{ n: i64 }}\nfn score() -> i64 {{ let v = \"abc\"; return v.len(); }}\n"
    );
    assert_build("impl_for_text", &text, &[], 77);
    let again = format!(
        "struct String {{ addr: i64, len: i64, cap: i64 }}\n{block}\
         impl P for String {{ fn len(self) -> i64 {{ return 77; }} }}\n\
         fn score() -> i64 {{ let q = String {{ addr: 0, len: 3, cap: 4 }}; return q.len(); }}\n"
    );
    assert_build("impl_for_copy", &again, &[], 77);
}

/// A list or a map that std gives is the one of std, also without a written type: it has the `impl`
/// for the list, and not the method of the own type with the name `Vec` or `Map`.
// Mutant: `std_result` gives the type as it is.
#[test]
fn a_list_without_a_type_is_the_one_of_std() {
    let block = "trait P { fn len(self) -> i64 }\n";
    let list = "let mut r = array<i64>.new(); r.push(1);";
    let map = "let mut r = map<i64, i64>.new(); r.insert(1, 2);";
    let pushed = "let r = vec_push(vec_new(), 1);";
    let written = "let mut r: array<i64> = array<i64>.new(); r.push(1);";
    let score = |own: &str, of: &str, make: &str| {
        format!(
            "{own}{block}impl P for {of} {{ fn len(self) -> i64 {{ return 77; }} }}\n\
             fn score() -> i64 {{ {make} return r.len(); }}\n"
        )
    };
    let record = "struct Vec { n: i64 }\n";
    let sum = "enum Vec { A(i64), B }\n";
    for (stem, own, of, make, expected) in [
        ("for_list", record, "vec", list, 77),
        ("for_list_pushed", record, "vec", pushed, 77),
        ("for_list_written", record, "vec", written, 77),
        ("for_map", "struct Map { n: i64 }\n", "map", map, 77),
        ("own_struct", record, "Vec", list, 1),
        ("own_enum", sum, "Vec", list, 1),
        ("own_enum_pushed", sum, "Vec", pushed, 1),
        ("own_value", record, "Vec", "let r = Vec { n: 1 };", 77),
    ] {
        assert_build(
            &format!("bare_{stem}"),
            &score(own, of, make),
            &[],
            expected,
        );
    }
    // A function of the `impl` without `self` is no method of a value.
    let without = score(sum, "vec", list).replace("len(self)", "len(k: i64)");
    assert_build("bare_without_self", &without, &[], 1);
    // The call itself, also in parentheses, gives the list of std: the last release refused the
    // one and gave the method of the own type for the other.
    for (stem, call) in [
        ("bare_call", "vec_push(vec_new(), 1)"),
        ("bare_parens", "(vec_push(vec_new(), 1))"),
    ] {
        let main = score(sum, "Vec", "").replace("return r.len()", &format!("return {call}.len()"));
        assert_build(stem, &main, &[], 1);
    }
}

/// `T` of an imported `pick<T>` is the type of the call: `mindc test` cut 300 to 44 where the
/// calling file imports a `type T = u8`. Release 0.10.6 gave 300.
// Mutant: the parameter or the result is read with the aliases of the calling file.
#[test]
fn a_type_parameter_is_no_alias_of_the_calling_file() {
    let t = "pub type T = u8;\n";
    let g = "pub fn pick<T>(a: T, b: T, k: i64) -> T { if k > 0 { return a; } return b; }\n\
             pub fn twice<T>(a: T) -> T { let c: T = a; return c; }\n\
             pub fn first<T>(a: T, n: i64) -> i64 { return n; }\n";
    for (stem, body, wanted) in [
        ("pick", "return g.pick(300, 5, 1);", 300),
        (
            "sum",
            "return g.pick(300, 5, 0) + g.pick(400, 500, 1);",
            405,
        ),
        ("bound", "let a: i64 = g.twice(300); return a;", 300),
        (
            "record",
            "let r = R { a: 300, b: 2 }; return g.first(r, 7);",
            7,
        ),
        (
            "own_use",
            "let x = 300; let c: T = x as T; return c as i64;",
            44,
        ),
    ] {
        let main = format!(
            "import t;\nimport g;\nstruct R {{ a: i64, b: i64 }}\n\
             fn value() -> i64 {{ {body} }}\n\
             fn score() -> i64 {{ if value() == {wanted} {{ return 1; }} return 0; }}\n"
        );
        let (passes, log) = eval_passes(&format!("alias_{stem}"), &main, &[("t", t), ("g", g)], 1);
        assert!(passes, "{stem}: {log}");
    }
    // The file that declares the function has the alias too, and uses it.
    let main = "import t;\nfn id<T>(a: T) -> T { let c: T = a; return c; }\n\
                fn cut(a: i64) -> T { return a as T; }\n\
                fn go(a: i64) -> i64 { let k: i64 = id(a); return k; }\n\
                fn score() -> i64 { if go(300) != 300 { return 0; } return cut(300) as i64; }\n";
    assert_both("alias_in_the_file", main, &[("t", t)], 44);
}
