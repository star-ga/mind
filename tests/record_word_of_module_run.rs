// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A raw load or store of a word of a record reaches, in `mindc test`, the field that the build
//! reaches, also for a struct of an imported module. The module of a literal is not guessed:
//! where the structs of one name differ at the offset, `mindc test` stops and says so.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test record_word_of_module_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Outcome, assert_both, eval_outcome};

/// A module with a struct `name` of `fields`: `fresh` builds `literal`, and `probe` runs `body`
/// on such a record `p`.
fn side(name: &str, fields: &str, literal: &str, body: &str) -> String {
    format!(
        "pub struct {name} {{ {fields} }}\n\
         pub fn fresh() -> {name} {{ return {name} {{ {literal} }}; }}\n\
         pub fn probe() -> i64 {{ let p = fresh(); {body} }}\n"
    )
}

const CALL: &str = "import side;\nfn score() -> i64 { return side.probe(); }";

const LAYOUTS: &str = "is declared with more than one layout in this program";

#[test]
fn a_record_of_a_struct_that_one_module_declares_is_reached() {
    let pair = side(
        "Pair",
        "a: i64, b: i64",
        "a: 5, b: 7",
        "return __mind_load_i64(p + 8);",
    );
    assert_both("word_of_a_module_record", CALL, &[("side", &pair)], 7);
    let outside = "import side;\nfn score() -> i64 { let p = side.fresh();\n\
        __mind_store_i64(p + 8, 9); return __mind_load_i64(p + 8) * 10 + side.probe(); }";
    assert_both("word_of_a_returned_record", outside, &[("side", &pair)], 97);
}

/// Two modules with one struct name: a word is reached where both put the same field there.
#[test]
fn two_structs_of_one_name_are_reached_where_they_agree() {
    let first = side(
        "Pair",
        "a: i64, b: i64",
        "a: 5, b: 7",
        "return __mind_load_i64(p + 8);",
    );
    let second = "pub struct Pair { a: i64, b: i64, c: i64 }\n\
        pub fn second() -> i64 { let p = Pair { a: 1, b: 3, c: 5 };\n\
        return __mind_load_i64(p + 8); }\n";
    let main = "import side;\nimport other;\n\
        fn score() -> i64 { return side.probe() * 10 + other.second(); }";
    let modules = [("side", first.as_str()), ("other", second)];
    assert_both("word_of_two_records", main, &modules, 73);
    let past = "pub struct Pair { a: i64, b: i64, c: i64 }\n\
        pub fn second() -> i64 { let p = Pair { a: 1, b: 3, c: 5 };\n\
        return __mind_load_i64(p + 16); }\n";
    let modules = [("side", first.as_str()), ("other", past)];
    assert_test_refuses("word_past_one_of_two", main, &modules, LAYOUTS);
}

#[test]
fn two_structs_of_one_name_that_differ_at_the_offset_are_an_error() {
    let first = side(
        "Pair",
        "a: i64, b: i64",
        "a: 5, b: 7",
        "return __mind_load_i64(p + 8);",
    );
    let second = "pub struct Pair { x: i64, y: i64 }\n\
        pub fn second() -> i64 { let p = Pair { x: 1, y: 3 }; return __mind_load_i64(p + 8); }\n";
    let main = "import side;\nimport other;\n\
        fn score() -> i64 { return side.probe() * 10 + other.second(); }";
    let modules = [("side", first.as_str()), ("other", second)];
    assert_test_refuses("other_names", main, &modules, LAYOUTS);
    let float = side(
        "Pair",
        "a: i64, b: f64",
        "a: 5, b: 7.0",
        "return __mind_load_i64(p + 8);",
    );
    let main = "import side;\nstruct Pair { a: i64, b: i64 }\n\
        fn score() -> i64 { return side.probe(); }";
    assert_test_refuses("float_beside_word", main, &[("side", &float)], LAYOUTS);
}

#[test]
fn an_offset_is_the_value_that_is_added() {
    let main = "const K: i64 = 8;\nstruct Three { a: i64, b: i64, c: i64 }\n\
        fn score() -> i64 { let p = Three { a: 1, b: 2, c: 3 }; let n: i64 = 16;\n\
        return __mind_load_i64(p + 8 * 1) * 100 + __mind_load_i64(p + K) * 10\n\
        + __mind_load_i64(p + n) + __mind_load_i64(p + 4 + 4); }";
    assert_both("word_at_a_computed_offset", main, &[], 225);
}

/// A field stands at the byte offset that the widths in front of it give.
#[test]
fn every_integer_field_of_one_word_counts() {
    let main = "type W = i64;\nstruct Wide { a: u64, b: i64 }\nstruct Named { a: W, b: i64 }\n\
        struct Narrow { a: u8, b: i64 }\nstruct Halves { a: u32, b: u32, c: i64 }\n\
        fn score() -> i64 { let w = Wide { a: 1, b: 2 }; let n = Named { a: 3, b: 4 };\n\
        let s = Narrow { a: 5, b: 6 }; let h = Halves { a: 7, b: 8, c: 9 };\n\
        return __mind_load_i64(w) + __mind_load_i64(n + 8) * 2 + __mind_load_i64(s + 8) * 3\n\
        + __mind_load_i64(h + 8) * 4; }";
    assert_both("words_behind_other_fields", main, &[], 63);
}

#[test]
fn a_word_of_a_record_in_a_field_is_reached() {
    let main = "struct Pair { a: i64, b: i64 }\nstruct Outer { n: i64, inner: Pair }\n\
        fn score() -> i64 { let o = Outer { n: 1, inner: Pair { a: 5, b: 7 } }; let k = 4;\n\
        __mind_store_i64(o.inner + k * 2, 9); return __mind_load_i64(o.inner + k + k); }";
    assert_both("word_of_an_inner_record", main, &[], 9);
}

/// `mindc test` stops, and says `why`.
fn assert_test_refuses(stem: &str, main: &str, modules: &[(&str, &str)], why: &str) {
    match eval_outcome(stem, main, modules) {
        Outcome::Refused(log) => assert!(log.contains(why), "{stem}: {log}"),
        _ => panic!("{stem} is accepted"),
    }
}

/// The same fields in another order, whatever literal made the record.
#[test]
fn two_orders_of_the_same_fields_are_an_error() {
    let pair = side(
        "Pair",
        "a: i64, b: i64",
        "a: 5, b: 7",
        "return __mind_load_i64(p + 8);",
    );
    let bodies = [
        "let p = side.fresh(); __mind_store_i64(p, 9); return p.a;",
        "let q = Pair { b: 1, a: 2 }; return side.probe() * 10 + __mind_load_i64(q + 8);",
        "let q = Pair { a: 2, b: 1 }; let p = side.fresh(); return __mind_load_i64(p + 8) + q.a;",
    ];
    for (at, body) in bodies.iter().enumerate() {
        let main = format!(
            "import side;\nstruct Pair {{ b: i64, a: i64 }}\nfn score() -> i64 {{ {body} }}"
        );
        let stem = format!("two_orders_{at}");
        assert_test_refuses(&stem, &main, &[("side", &pair)], LAYOUTS);
    }
}

/// The name in a literal or a constant does not tell the struct that the build takes: a dotted
/// name, a constant of another module, an imported name.
#[test]
fn a_name_that_two_structs_end_in_is_an_error() {
    let zed = "import x.s;\npub struct Pair { a: i64, b: i64 }\n";
    let inner = "pub struct Pair { b: i64, a: i64 }\n";
    let main = "import zed as s;\n\
        fn score() -> i64 { let p = s.Pair { a: 1, b: 2 }; return __mind_load_i64(p); }";
    assert_test_refuses("dotted", main, &[("zed", zed), ("x/s", inner)], LAYOUTS);
    let left = "pub struct Pair { a: u8, b: u8, c: i64 }\n\
        pub const P: Pair = Pair { a: 1, b: 2, c: 3 };\n";
    let main = "import left;\nstruct Pair { a: i64, b: i64, c: i64 }\n\
        fn score() -> i64 { let p = left.P; return __mind_load_i64(p + 8); }";
    assert_test_refuses("const_narrow", main, &[("left", left)], LAYOUTS);
    let first = "pub struct Pair { a: i64, b: i64 }\n";
    let mid = "import side;\npub const P: Pair = Pair { a: 5, b: 7 };\n";
    let main = "import mid;\nstruct Pair { b: i64, a: i64 }\n\
        fn score() -> i64 { let p = mid.P; return __mind_load_i64(p); }";
    let modules = [("side", first), ("mid", mid)];
    assert_test_refuses("const_of_a_third", main, &modules, LAYOUTS);
    let used = "import zed;\npub struct Pair { a: i64, b: i64 }\n";
    let zed = "pub struct Pair { b: i64, a: i64 }\n";
    let main = "use side.Pair;\n\
        fn score() -> i64 { let p = Pair { a: 1, b: 2 }; return __mind_load_i64(p); }";
    let modules = [("side", used), ("zed", zed)];
    assert_test_refuses("used_name", main, &modules, LAYOUTS);
}

/// A literal by an alias has its words in the order of the literal in the build.
#[test]
fn a_struct_with_a_type_alias_is_reached_only_in_its_declared_order() {
    let main = "struct Pair { b: i64, a: i64 }\ntype P = Pair;\n\
        fn score() -> i64 { let p = Pair { b: 2, a: 1 }; return __mind_load_i64(p); }";
    assert_both("alias_in_declared_order", main, &[], 2);
    let main = "struct Pair { b: i64, a: i64 }\ntype P = Pair;\n\
        fn score() -> i64 { let p = Pair { a: 1, b: 2 }; return __mind_load_i64(p); }";
    assert_test_refuses("alias_other_order", main, &[], "has a type alias");
    let main = "struct Pair { b: i64, a: i64 }\ntype P = Pair;\n\
        fn score() -> i64 { let p = P { a: 1, b: 2 }; return __mind_load_i64(p); }";
    let why = "read the field by its name";
    assert_test_refuses("literal_by_alias", main, &[], why);
    let main = "struct Narrow { a: u8, b: i64 }\ntype M = Narrow;\n\
        fn score() -> i64 { let p = Narrow { a: 1, b: 2 }; return __mind_load_i64(p + 8); }";
    assert_test_refuses("alias_narrow", main, &[], "has a type alias");
}

/// The width of a field that an alias of another module types is not sure.
#[test]
fn a_field_behind_an_alias_of_another_module_is_an_error() {
    let types = "pub type Word = u32;\n";
    let pair = "import types;\n\
        pub struct Pair { a: types.Word, b: types.Word, c: i64 }\n\
        pub fn probe() -> i64 { let p = Pair { a: 1, b: 2, c: 3 };\n\
        return __mind_load_i64(p + 8); }\n";
    let modules = [("side", pair), ("types", types)];
    let why = "alias of another module";
    assert_test_refuses("foreign_field_alias", CALL, &modules, why);
}

/// A module under another word, and a constant of another module beside a local of its name.
#[test]
fn a_record_of_another_word_or_of_a_constant_is_reached() {
    let pair = "pub struct Pair { a: i64, b: i64 }\n\
        pub const P0: Pair = Pair { a: 1, b: 2 };\n";
    let main = "import side as s;\n\
        fn score() -> i64 { let p = s.Pair { a: 5, b: 7 }; return __mind_load_i64(p + 8); }";
    assert_both("word_of_a_renamed_module", main, &[("side", pair)], 7);
    let main = "import side;\nstruct Own { x: i64, y: i64 }\n\
        fn score() -> i64 { let P0 = Own { x: 5, y: 6 };\n\
        return __mind_load_i64(side.P0 + 8); }";
    assert_both("word_of_an_imported_const", main, &[("side", pair)], 2);
}

/// A literal of the program writes the fields of a struct of std in any order.
#[test]
fn a_literal_of_a_std_struct_in_another_order_has_the_declared_layout() {
    let main = "import std.string;\n\
        fn score() -> i64 { let s = String { len: 3, addr: 40, cap: 8 };\n\
        return __mind_load_i64(s + 8) * 10 + __mind_load_i64(s); }";
    assert_both("word_of_a_std_literal", main, &[], 70);
}

/// `std.map` and `std.string` are linked into each project, so their names have two layouts.
#[test]
fn a_struct_with_a_name_of_std_in_another_order_is_an_error() {
    let map = side(
        "Map",
        "vals_addr: i64, keys_addr: i64, len: i64, cap: i64",
        "vals_addr: 1, keys_addr: 1, len: 3, cap: 4",
        "__mind_store_i64(p, 9); return __mind_load_i64(p);",
    );
    assert_test_refuses("own_map", CALL, &[("side", &map)], LAYOUTS);
    let string = side(
        "String",
        "len: i64, addr: i64, cap: i64",
        "len: 1, addr: 2, cap: 3",
        "return __mind_load_i64(p);",
    );
    assert_test_refuses("own_string", CALL, &[("side", &string)], LAYOUTS);
    let len = side(
        "String",
        "len: i64, addr: i64, cap: i64",
        "len: 1, addr: 2, cap: 3",
        "return __mind_load_i64(p + 16);",
    );
    assert_both("word_where_both_strings_agree", CALL, &[("side", &len)], 3);
}

/// A field that holds a record has an address in the build and none here.
#[test]
fn a_load_of_a_field_that_holds_a_record_is_an_error() {
    let main = "struct Pair { a: i64, b: i64 }\nstruct Outer { n: i64, inner: Pair }\n\
        fn score() -> i64 { let o = Outer { n: 1, inner: Pair { a: 5, b: 7 } };\n\
        return __mind_load_i64(o + 8); }";
    assert_test_refuses("record_field", main, &[], "holds no integer");
}

/// Inside of a field, in front of the record, past the last field, and a field that is no
/// integer word.
#[test]
fn a_place_that_is_no_integer_word_is_an_error() {
    let offsets = [
        ("inside", "4"),
        ("before", "(0 - 8)"),
        ("past", "8 * 2"),
        ("float", "8"),
    ];
    for (name, offset) in offsets {
        let main = format!(
            "struct Pair {{ first: i64, second: f64 }}\n\
             fn score() -> i64 {{ let p = Pair {{ first: 5, second: 7.0 }};\n\
             let word = __mind_load_i64(p + {offset}); return 1; }}"
        );
        let stem = format!("no_integer_word_{name}");
        assert_test_refuses(&stem, &main, &[], "no integer field of one word");
    }
}
