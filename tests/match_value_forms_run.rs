// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `match` finds the variant of its value in each form that a build takes, on both engines:
//! the number of a variant, a variant built by place and read by the names of its fields, and a
//! variant built with names and read by place. Two modules can declare an enum of one name with
//! other orders of its variants and fields. The number is the written one, but a list keeps the
//! place of a variant: what `vec_get` gives is the variant itself.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, eval_passes};

const PLAIN: &str = "enum C { A, B }\n";
const NAMED: &str = "enum M { V { x: i64, y: i64 }, N }\n";

/// Each body is the one of `score`, behind `head`.
fn one_file(head: &str, rows: &[(&str, &str, i64)]) {
    for (stem, body, want) in rows {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_both(stem, &main, &[], *want);
    }
}

#[test]
fn the_number_of_a_variant_meets_its_pattern() {
    let rows = [
        (
            "cast_value",
            "let k = C::B as i64; return match k { C::A => 1, C::B => 2, _ => 0 };",
            2,
        ),
        (
            "cast_first",
            "let k = C::A as i64; return match k { C::A => 1, C::B => 2, _ => 0 };",
            1,
        ),
        (
            "plain_number",
            "let k: i64 = 1; return match k { C::A => 1, C::B => 2, _ => 0 };",
            2,
        ),
        (
            "no_variant",
            "let k: i64 = 7; return match k { C::A => 1, C::B => 2, _ => 9 };",
            9,
        ),
        (
            "as_statement",
            "let k = C::B as i64; let mut r: i64 = 0; \
             match k { C::A => { r = 1; }, C::B => { r = 2; }, _ => { r = 9; }, } return r;",
            2,
        ),
    ];
    one_file(PLAIN, &rows);
}

#[test]
fn a_field_of_a_variant_built_by_place_is_read_by_its_name() {
    let rows = [
        (
            "by_name",
            "let m = M::V(3, 7); return match m { M::V { x, y } => x * 10 + y, _ => 0 };",
            37,
        ),
        (
            "by_name_turned",
            "let m = M::V(3, 7); return match m { M::V { y, x } => x * 10 + y, _ => 0 };",
            37,
        ),
        (
            "by_one_name",
            "let m = M::V(3, 7); return match m { M::V { y, .. } => y, _ => 0 };",
            7,
        ),
        (
            "by_place",
            "let m = M::V { y: 7, x: 3 }; return match m { M::V(a, b) => a * 10 + b, _ => 0 };",
            37,
        ),
        (
            "other_variant",
            "let m = M::N; return match m { M::V { x, y } => x * 10 + y, _ => 5 };",
            5,
        ),
    ];
    one_file(NAMED, &rows);
}

const LEFT: &str = "pub enum C { A, B }\npub enum M { V { x: i64, y: i64 }, N }\n\
                    pub fn make() -> M { return M::V(3, 7); }\n\
                    pub fn read_left(m: M) -> i64 { return match m { M::V { x, y } => x * 10 + y, \
                    M::N => 0 }; }\n";
const RIGHT: &str = "pub enum M { N, V { y: i64, x: i64 } }\n\
                     pub fn make() -> M { return M::V(8, 1); }\n\
                     pub fn read_right(m: M) -> i64 { return match m { M::V { x, y } => x * 10 + y, \
                     M::N => 0 }; }\n";

#[test]
fn an_imported_variant_is_read_by_the_names_of_its_module() {
    let both = "import left;\nimport right;\n";
    let one = "import left;\n";
    let left = "return match left.make() { left.M::V { x, y } => x * 10 + y, _ => 0 };";
    let right = "return match right.make() { right.M::V { x, y } => x * 10 + y, _ => 0 };";
    let there = "return left.read_left(left.make());";
    let there_right = "return right.read_right(right.make());";
    let number = "let k = left.C::B as i64; \
                  return match k { left.C::A => 1, left.C::B => 2, _ => 0 };";
    let rows = [
        ("two_modules_left", both, left, 37),
        ("two_modules_right", both, right, 18),
        ("two_modules_there", both, there, 37),
        ("two_modules_there_right", both, there_right, 18),
        ("one_module", one, left, 37),
        ("one_module_there", one, there, 37),
        ("imported_number", one, number, 2),
    ];
    let modules = [("left", LEFT), ("right", RIGHT)];
    for (stem, head, body, want) in rows {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_both(stem, &main, &modules, want);
    }
}

const GAPS: &str = "enum C { A = 10, B = 300, D = 70000 }\n";
const FROM_ONE: &str = "enum C { A = 1, B = 2, D = 3 }\n";
const PICK: &str = "fn pick(k: i64) -> i64 { \
                    return match k { C::A => 1, C::B => 2, C::D => 3, _ => 9 }; }\n";

#[test]
fn the_written_number_of_a_variant_meets_its_pattern() {
    let gaps = [
        ("gaps_cast", "return pick(C::D as i64);", 3),
        ("gaps_number", "return pick(300);", 2),
        // The place of `D`, which is the number of no variant.
        ("gaps_place", "return pick(2);", 9),
        (
            "gaps_small_type",
            "let k = C::D as i32; return match k { C::A => 1, C::B => 2, C::D => 3, _ => 9 };",
            3,
        ),
        (
            "gaps_no_rest",
            "let k = C::B as i64; return match k { C::A => 1, C::B => 2, C::D => 3 };",
            2,
        ),
        (
            "gaps_guard",
            "let k = C::B as i64; \
             return match k { C::A => 1, C::B if k > 500 => 2, C::B => 4, _ => 9 };",
            4,
        ),
        (
            "gaps_statement",
            "let k = C::B as i64; let mut r: i64 = 0; \
             match k { C::A => { r = 1; }, C::B => { r = 2; }, _ => { r = 9; }, } return r;",
            2,
        ),
        (
            "gaps_inner",
            "let k = C::D as i64; let c = C::B; return match c { C::A => 1, \
             C::B => match k { C::D => 7, _ => 9 }, C::D => 3 };",
            7,
        ),
        (
            "gaps_of_the_enum",
            "let c = C::D; return match c { C::A => 1, C::D => 3, _ => 9 };",
            3,
        ),
    ];
    one_file(&format!("{GAPS}{PICK}"), &gaps);
    let from_one = [
        ("from_one_cast", "return pick(C::D as i64);", 3),
        ("from_one_number", "return pick(2);", 2),
        ("from_one_zero", "return pick(0);", 9),
    ];
    one_file(&format!("{FROM_ONE}{PICK}"), &from_one);
    let below = "enum N { Bad = -1, Good = 5 }\n";
    let number = "let k = N::Bad as i64; return match k { N::Bad => 4, N::Good => 6, _ => 9 };";
    one_file(below, &[("below_zero", number, 4)]);
}

/// `score()` is `expected` in the build. The memory of the evaluator keeps no variant: it says so
/// and never gives another value.
fn listed(stem: &str, head: &str, body: &str, expected: i64) {
    let main = format!("import std.vec;\nimport std.map;\n{head}fn score() -> i64 {{ {body} }}");
    assert_build(stem, &main, &[], expected);
    let (ok, log) = eval_passes(stem, &main, &[], expected);
    assert!(ok || log.contains("expected an i64"), "{stem}\n{log}");
}

/// `score()` is `expected` in the build; `mindc test` names the method of a map that it lacks.
fn keyed(stem: &str, body: &str, expected: i64) {
    let main = format!("import std.vec;\nimport std.map;\n{GAPS}fn score() -> i64 {{ {body} }}");
    assert_build(stem, &main, &[], expected);
    let (ok, log) = eval_passes(stem, &main, &[], expected);
    assert!(
        !ok && log.contains("unknown method .insert()"),
        "{stem}\n{log}"
    );
}

/// A list in a list holds places too. `mindc test` does not read a list out of a list.
#[test]
fn a_variant_out_of_a_list_in_a_list_is_that_variant() {
    let main = format!(
        "import std.vec;\n{GAPS}fn rd(v: Vec) -> i64 {{ let k = vec_get(v, 0); \
         return match k {{ C::A => 1, C::B => 2, C::D => 3, _ => 9 }}; }}\n\
         fn score() -> i64 {{ let o = [[C::B, C::A], [C::A, C::A]]; \
         let v: Vec = vec_get(o, 0); return rd(v); }}"
    );
    assert_build("list_in_a_list", &main, &[], 2);
}

/// A round of a `for` over a list and the parts of an element say no more of a type than `vec_get`
/// does: a variant that went in comes out as that variant, a number as a number.
#[test]
fn a_loop_and_the_parts_of_an_element_read_as_a_list_does() {
    let arms = "{ C::A => 1, C::B => 2, C::D => 3, _ => 9 }";
    for (kind, value) in [("place", "C::B"), ("number", "C::B as i64")] {
        let rows = [
            ("loop", value.to_string()),
            ("some", format!("Some({value})")),
            ("tuple", format!("({value}, 4)")),
        ];
        for (row, element) in rows {
            let read = match row {
                "loop" => {
                    format!("let mut r: i64 = 0; for x in l {{ r = match x {arms}; }} return r;")
                }
                "some" => format!(
                    "return match vec_get(l, 0) {{ Some(k) => match k {arms}, None => 7 }};"
                ),
                _ => format!("let (a, b) = vec_get(l, 0); return match a {arms};"),
            };
            let main = format!(
                "import std.vec;\n{GAPS}fn score() -> i64 {{ \
                 let l = vec_push(vec_new(), {element}); {read} }}"
            );
            assert_build(&format!("{row}_{kind}"), &main, &[], 2);
        }
    }
    let main = format!(
        "import std.vec;\n{GAPS}fn total(l: Vec) -> i64 {{ let mut r: i64 = 0; \
         for x in l {{ if x == C::D {{ r = r + 1; }} }} return r; }}\n\
         fn score() -> i64 {{ return total(vec_push(vec_push(vec_new(), C::D), C::A)); }}"
    );
    assert_build("loop_compared_places", &main, &[], 1);
}

#[test]
fn a_variant_out_of_a_list_is_that_variant() {
    let first = "fn first(v: Vec) -> C { return vec_get(v, 0); }\n";
    let arms = "{ C::A => 1, C::B => 2, C::D => 3, _ => 9 }";
    let lists = [
        ("typed", "let v: Vec<C> = vec_push(vec_new(), C::B);"),
        ("open", "let v = vec_push(vec_new(), C::B);"),
        ("grown", "let mut v = vec_new(); v = vec_push(v, C::B);"),
    ];
    for (list, make) in lists {
        let compared = [
            ("eq", "vec_get(v, 0) == C::B"),
            ("ne", "C::A != vec_get(v, 0)"),
            ("result", "first(v) == C::B"),
        ];
        let compared =
            compared.map(|(row, holds)| (row, format!("if {holds} {{ return 2; }} return 6;")));
        let matched = [
            ("let", "let k: C = vec_get(v, 0);", "k"),
            ("match", "", "vec_get(v, 0)"),
            ("name", "let k = vec_get(v, 0);", "k"),
            ("integer", "let k: i64 = vec_get(v, 0);", "k"),
        ];
        let matched =
            matched.map(|(row, first, of)| (row, format!("{first} return match {of} {arms};")));
        for (row, body) in compared.into_iter().chain(matched) {
            let stem = format!("list_{list}_{row}");
            listed(
                &stem,
                &format!("{GAPS}{first}"),
                &format!("{make} {body}"),
                2,
            );
        }
    }
    let map = "let mut m: map<i64, C> = map_new(); m = map_insert(m, 1, C::B); ";
    let read = format!("{map}return match map_get(m, 1) {arms};");
    listed("map_match", GAPS, &read, 2);
    let same = format!("{map}if map_get(m, 1) == C::B {{ return 5; }} return 6;");
    listed("map_eq", GAPS, &same, 5);
    // The keys of a map are places too.
    let keys = "let mut m: map<C, i64> = map_new(); m.insert(C::B, 5); ";
    let read = format!("{keys}return match map_key_at(m, 0) {arms};");
    keyed("key_match", &read, 2);
    let same = format!("{keys}let k = map_key_at(m, 0); if k == C::B {{ return 5; }} return 6;");
    keyed("key_eq", &same, 5);
    // The numbers in a list of integers stay numbers.
    let numbers = "let v: Vec<i64> = vec_push(vec_new(), C::D as i64); ";
    let read = format!("{numbers}return match vec_get(v, 0) {arms};");
    listed("list_of_numbers", GAPS, &read, 3);
    let numbers = "let n = C::D as i64; let v = vec_push(vec_new(), n); ";
    let read = format!("{numbers}return match vec_get(v, 0) {arms};");
    listed("list_of_numbers_by_a_name", GAPS, &read, 3);
    let handle = "let v: Vec<C> = vec_push(vec_new(), C::B); let w: Vec = v; ";
    let read = format!("{handle}let k = vec_get(w, 0); return match k {arms};");
    listed("handle_of_a_typed_list", GAPS, &read, 2);
}

#[test]
fn an_imported_enum_with_written_numbers_meets_its_pattern() {
    let codes = "pub enum C { A = 10, B = 300, D = 70000 }\n\
                 pub fn pick(k: i64) -> i64 { return match k { C::A => 1, C::B => 2, C::D => 3, \
                 _ => 9 }; }\npub fn give() -> i64 { return C::D as i64; }\n";
    let rows = [
        ("codes_there", "return codes.pick(codes.give());", 3),
        (
            "codes_here",
            "let k = codes.give(); \
             return match k { codes.C::A => 1, codes.C::B => 2, codes.C::D => 3, _ => 9 };",
            3,
        ),
    ];
    for (stem, body, want) in rows {
        let main = format!("import codes;\nfn score() -> i64 {{ {body} }}");
        assert_both(stem, &main, &[("codes", codes)], want);
    }
    // The own enum of the same name has the variants in another order.
    let left = "pub enum C { A, B }\n";
    let main = "import left;\nenum C { B, A }\nfn score() -> i64 { let k = left.C::B as i64; \
                return match k { left.C::A => 1, left.C::B => 2, _ => 9 }; }";
    assert_both("codes_of_one_name", main, &[("left", left)], 2);
    // The list is made in the other module.
    let listed = "import std.vec;\npub enum C { A = 10, B = 300, D = 70000 }\n\
                  pub fn all() -> Vec { return vec_push(vec_new(), C::B); }\n";
    let main = "import std.vec;\nimport codes;\nfn score() -> i64 { let v = codes.all(); \
                return match vec_get(v, 0) { codes.C::A => 1, codes.C::B => 2, _ => 9 }; }";
    assert_build("list_of_the_other_module", main, &[("codes", listed)], 2);
}

#[test]
fn an_integer_is_compared_with_the_number_of_a_variant() {
    let head = "enum E { A, B, D }\nstruct S { state: i64 }\n\
                fn own() -> i64 { return E::B as i64; }\n";
    let rows = [
        ("own_eq", "if own() == E::B { return 5; } return 6;", 5),
        ("own_ne", "if own() != E::B { return 5; } return 6;", 6),
        ("own_less", "if own() < E::D { return 5; } return 6;", 5),
        (
            "cast_back",
            "let s = S { state: 1 }; let e = s.state as E; if e == E::B { return 5; } return 6;",
            5,
        ),
        (
            "cast_back_other",
            "let s = S { state: 2 }; let e = s.state as E; if e == E::B { return 5; } return 6;",
            6,
        ),
    ];
    one_file(head, &rows);
}
