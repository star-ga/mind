//! A part of a list, a map or a set holds the number that a `let` of its type gives.
//!
//! A literal in a store form was kept as written: `[-1]` of `u32` read back as -1, and a map of
//! `u8` kept 300. Both engines now read the number cut to the written type, with a warning: release
//! 0.11 refuses the number (E2408) and takes the cast.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test stored_width_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs::{self, Native};

const T: &str = "stored_width_run";

/// A body of `main` and the value that it returns: maps, sets, tuples and the calls of `std`.
/// The numbers are compared in the program: an exit status keeps 8 bits only.
const KEYED: &[(&str, &str, i32)] = &[
    (
        "map_literal",
        "let m: map<i64, u8> = {1: 300}\n if m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "map_insert",
        "let mut m: map<i64, u8> = {}\n m.insert(1, 300)\n if m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "map_of_u32",
        "let mut m: map<i64, u32> = {}\n m.insert(1, -1)\n \
         if m.get(1) == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "map_key",
        "let mut m: map<u8, i64> = {}\n m.insert(300, 7)\n return m.get(300) + m.get(44);",
        14,
    ),
    (
        "map_insert_call",
        "let mut m: map<i64, u8> = map_new()\n m = map_insert(m, 1, 300)\n if map_get(m, 1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "vec_push_call",
        "let mut v: Vec<u8> = vec_new()\n v = vec_push(v, 300)\n if vec_get(v, 0) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "set_literal_and_add",
        "let s: set<u8> = {300}\n let mut t: set<u8> = {}\n t.add(301)\n \
         return s.contains(44) + t.contains(45);",
        2,
    ),
    (
        "tuple_parts",
        "let t: (u8, u32) = (300, -1)\n if t.1 == 4294967295 && t.0 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "set_keeps_one_element",
        "let mut s: set<u8> = {}\n s.add(300)\n s.add(44)\n return s.length;",
        1,
    ),
    (
        "map_of_i32",
        "let mut m: map<i64, i32> = {}\n m.insert(1, 3000000000)\n if m.get(1) == -1294967296 { return 1; }\n return 2;",
        1,
    ),
    (
        "through_a_field",
        "let b: Shelf = Shelf { m: {} }\n b.m.insert(1, 300)\n if b.m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "through_a_parameter",
        "let m: map<i64, u8> = {}\n put(m, 300)\n if m.get(2) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "in_a_loop",
        "let mut m: map<i64, u8> = {}\n for i in 300..303 { m.insert(i, i) }\n if m.get(301) == 45 { return 1; }\n return 2;",
        1,
    ),
    (
        "from_a_call",
        "let mut m: map<i64, u8> = {}\n m.insert(1, big())\n if m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "a_key_with_a_name",
        "let mut m: map<u8, i64> = {}\n for i in 300..303 { m.insert(i, 1) }\n let n: i64 = 301\n if m.get(n) == 1 { return 1; }\n return 2;",
        1,
    ),
];

/// The same for lists, which `mindc test` reads too.
const LISTS: &[(&str, &str, i32)] = &[
    (
        "u32_from_minus_one",
        "let a: array<u32> = [-1, 2]\n if a[0] == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "u32_from_a_difference",
        "let a: array<u32> = [0 - 1, 2]\n if a[0] == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "fixed_u32",
        "let a: [u32; 2] = [-1, 2]\n if a[0] == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "byte_of_a_literal",
        "let a: array<u8> = [300, 2]\n if a[0] as i64 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "byte_of_a_sum",
        "let a: array<u8> = [200 + 100]\n if a[0] as i64 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "i32_from_its_bits",
        "let a: array<i32> = [0xFFFFFFFF]\n if a[0] == -1 { return 1; }\n return 2;",
        1,
    ),
    (
        "pushed",
        "let mut a: array<u8> = [1]\n a.push(-1)\n if a[1] as i64 == 255 { return 1; }\n return 2;",
        1,
    ),
    (
        "stored_at_an_index",
        "let mut a: array<u8> = [1]\n a[0] = 300\n if a[0] as i64 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "computed_sum",
        "let x: u8 = 200\n let y: u8 = 100\n let a: array<u8> = [x + y]\n if a[0] as i64 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "scalar_let",
        "let a: u32 = -1\n let q: u8 = 300\n if a == 4294967295 && q == 44 { return 1; }\n return 2;",
        1,
    ),
];

/// The rows of `KEYED` that store such a number, each with the cast that release 0.11 asks for.
const KEYED_WITH_CASTS: &[(&str, &str, i32)] = &[
    (
        "cast_map_literal",
        "let m: map<i64, u8> = {1: 300 as u8}\n if m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_map_insert",
        "let mut m: map<i64, u8> = {}\n m.insert(1, 300 as u8)\n if m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_map_of_u32",
        "let mut m: map<i64, u32> = {}\n m.insert(1, -1 as u32)\n \
         if m.get(1) == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_map_key",
        "let mut m: map<u8, i64> = {}\n m.insert(300 as u8, 7)\n return m.get(300 as u8) + m.get(44);",
        14,
    ),
    (
        "cast_map_insert_call",
        "let mut m: map<i64, u8> = map_new()\n m = map_insert(m, 1, 300 as u8)\n if map_get(m, 1) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_vec_push_call",
        "let mut v: Vec<u8> = vec_new()\n v = vec_push(v, 300 as u8)\n if vec_get(v, 0) == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_set_literal_and_add",
        "let s: set<u8> = {300 as u8}\n let mut t: set<u8> = {}\n t.add(301 as u8)\n \
         return s.contains(44) + t.contains(45);",
        2,
    ),
    (
        "cast_tuple_parts",
        "let t: (u8, u32) = (300 as u8, -1 as u32)\n if t.1 == 4294967295 && t.0 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_set_keeps_one_element",
        "let mut s: set<u8> = {}\n s.add(300 as u8)\n s.add(44)\n return s.length;",
        1,
    ),
    (
        "cast_map_of_i32",
        "let mut m: map<i64, i32> = {}\n m.insert(1, 3000000000 as i32)\n if m.get(1) == -1294967296 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_through_a_field",
        "let b: Shelf = Shelf { m: {} }\n b.m.insert(1, 300 as u8)\n if b.m.get(1) == 44 { return 1; }\n return 2;",
        1,
    ),
];

/// The rows of `LISTS` that store such a number, each with the cast that release 0.11 asks for.
const LISTS_WITH_CASTS: &[(&str, &str, i32)] = &[
    (
        "cast_u32_from_minus_one",
        "let a: array<u32> = [-1 as u32, 2]\n if a[0] == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_fixed_u32",
        "let a: [u32; 2] = [-1 as u32, 2]\n if a[0] == 4294967295 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_byte_of_a_literal",
        "let a: array<u8> = [300 as u8, 2]\n if a[0] as i64 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_pushed",
        "let mut a: array<u8> = [1]\n a.push(-1 as u8)\n if a[1] as i64 == 255 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_stored_at_an_index",
        "let mut a: array<u8> = [1]\n a[0] = 300 as u8\n if a[0] as i64 == 44 { return 1; }\n return 2;",
        1,
    ),
    (
        "cast_scalar_let",
        "let a: u32 = -1 as u32\n let q: u8 = 300 as u8\n if a == 4294967295 && q == 44 { return 1; }\n return 2;",
        1,
    ),
];

const HEADER: &str = "struct Shelf { m: map<i64, u8> }
fn put(m: map<i64, u8>, v: i64) { m.insert(2, v) }
fn big() -> i64 { return 300; }
";

fn program(body: &str) -> String {
    format!("{HEADER}fn main() -> i64 {{\n    {body}\n}}\n")
}

fn built(cases: &[(&str, &str, i32)]) {
    let mut wrong = Vec::new();
    for (name, body, want) in cases {
        match legs::mlir_exit(T, name, &program(body)) {
            Some(status) if status != *want => wrong.push(format!("{name}: {status}, not {want}")),
            _ => {}
        }
        match legs::native(T, name, &program(body)) {
            Native::Ran(status) if status != *want => {
                wrong.push(format!("{name}: native {status}, not {want}"));
            }
            Native::Failed(why) => wrong.push(format!("{name}: native {why}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_map_a_set_a_tuple_and_a_call_hold_the_cut_number() {
    built(KEYED);
}

#[test]
fn a_list_holds_the_cut_number() {
    built(LISTS);
}

#[test]
fn a_cast_gives_the_cut_number() {
    built(KEYED_WITH_CASTS);
    built(LISTS_WITH_CASTS);
}

#[test]
fn the_evaluator_reads_the_same_lists() {
    let mut tests = String::new();
    for (name, body, want) in LISTS.iter().chain(LISTS_WITH_CASTS) {
        tests += &format!("fn {name}() -> i64 {{\n    {body}\n}}\n");
        tests += &format!("#[test]\nfn t_{name}() {{ assert {name}() == {want}; }}\n");
    }
    let (rc, out) = legs::eval_test(T, "evaluator", &tests);
    assert_eq!(rc, 0, "{out}");
    assert!(
        out.contains(&format!(
            "{} passed; 0 failed",
            LISTS.len() + LISTS_WITH_CASTS.len()
        )),
        "{out}"
    );
}

/// A literal above the largest number of its part is a warning at its place, and nothing is
/// refused. A negative number has none.
#[test]
fn a_literal_above_its_part_is_a_warning() {
    for (name, body, warns) in [
        (
            "map_literal",
            "let m: map<i64, u8> = {1: 300}\n return m.get(1);",
            true,
        ),
        (
            "insert",
            "let mut m: map<i64, u8> = {}\n m.insert(1, 300)\n return 0;",
            true,
        ),
        (
            "set_add",
            "let mut s: set<u8> = {}\n s.add(300)\n return 0;",
            true,
        ),
        (
            "call",
            "let mut v: Vec<u8> = vec_new()\n v = vec_push(v, 300)\n return 0;",
            true,
        ),
        (
            "negative",
            "let mut m: map<i64, u32> = {}\n m.insert(1, -1)\n return 0;",
            false,
        ),
    ] {
        // Another test of this file has a program with this name.
        let (rc, out) = legs::check(T, &format!("{name}_warned"), &program(body));
        assert_eq!(rc, 0, "{name}: {out}");
        assert_eq!(out.contains("above the largest"), warns, "{name}: {out}");
    }
}

/// Each way to store or to read such a number says so, a number below zero too, and names release 0.11.
#[test]
fn a_literal_outside_of_its_part_waits_for_its_refusal() {
    for (name, body) in [
        (
            "map_literal",
            "let m: map<i64, u8> = {1: 300}\n return m.get(1);",
        ),
        (
            "negative",
            "let mut m: map<i64, u32> = {}\n m.insert(1, -1)\n return 0;",
        ),
        ("read_key", "let m: map<u8, i64> = {}\n return m.get(300);"),
        (
            "read_key_call",
            "let m: map<u8, i64> = map_new()\n return map_get(m, 300);",
        ),
        (
            "read_element",
            "let s: set<u8> = {}\n return s.contains(300);",
        ),
    ] {
        let (rc, out) = legs::check(T, &format!("{name}_waits"), &program(body));
        let said = "release 0.11 refuses it (E2408)";
        assert!(rc == 0 && out.contains(said), "{name}: {out}");
    }
}

const LARGE: &str = "18446744073709551615";

/// A body of `main` with `M` for the largest `u64`, and the value that it returns. std declares
/// an `i64` for each word of a list or a map: the written type, or no type at all, decides.
const LARGE_WORDS: &[(&str, &str, i32)] = &[
    (
        "pushed_into_a_new_list",
        "let a: Vec<u64> = vec_push(vec_new(), M)\n if vec_get(a, 0) == M { return 7; }\n return 8;",
        7,
    ),
    (
        "map_value",
        "let e: map<i64, u64> = map_new()\n let m = map_insert(e, 1, M)\n let x: u64 = map_get(m, 1)\n return (x / 3 % 1000) as i64;",
        205,
    ),
    (
        "map_key",
        "let e: map<u64, i64> = map_new()\n let m = map_insert(e, M, 4)\n return map_get(m, M) + map_len(m) * 10;",
        14,
    ),
    (
        "nobody_wrote_the_element",
        "let mut v = vec_new()\n v = vec_push(v, M)\n let x = vec_get(v, 0) as u64\n return (x / 3 % 1000) as i64;",
        205,
    ),
    (
        "field",
        "let s: Words = Words { v: vec_push(vec_new(), M) }\n if vec_get(s.v, 0) == M { return 7; }\n return 8;",
        7,
    ),
    (
        "parameter",
        "return third(vec_push(vec_new(), M)) as i64;",
        205,
    ),
    (
        "loop_and_compare",
        "let mut v = vec_new()\n for i in 0..3 { v = vec_push(v, M) }\n if vec_get(v, 2) == M { return 7; }\n return 8;",
        7,
    ),
    (
        "usize_list",
        "let a: Vec<usize> = vec_push(vec_new(), M)\n let x: usize = vec_get(a, 0)\n return (x / 3 % 1000) as i64;",
        205,
    ),
    (
        "set_at",
        "let a: Vec<u64> = vec_push(vec_new(), 1)\n vec_set(a, 0, M)\n let x: u64 = vec_get(a, 0)\n return (x / 3 % 1000) as i64;",
        205,
    ),
    (
        "two_pushes",
        "let a: Vec<u64> = vec_push(vec_push(vec_new(), M), 1)\n let x: u64 = vec_get(a, 0)\n return (x / 3 % 1000) as i64;",
        205,
    ),
    (
        "pattern_of_an_unwritten_element",
        "let mut v = vec_new()\n v = vec_push(v, M)\n return match vec_get(v, 0) { M => 7, _ => 8 };",
        7,
    ),
    (
        "read_of_an_unwritten_map",
        "let e = map_new()\n let m = map_insert(e, 1, M)\n if M == map_get(m, 1) { return 7; }\n return 8;",
        7,
    ),
];

/// The type of the place says another integer type: it keeps its low bits, with a warning.
const CUT_WORDS: &[(&str, &str, i32)] = &[
    (
        "i64_list",
        "let a: Vec<i64> = vec_push(vec_new(), M)\n if vec_get(a, 0) == -1 { return 7; }\n return 8;",
        7,
    ),
    (
        "i64_list_twice",
        "let a: Vec<i64> = vec_push(vec_push(vec_new(), M), 1)\n if vec_get(a, 0) == -1 { return 7; }\n return 8;",
        7,
    ),
    (
        "i64_key",
        "let e: map<i64, u64> = map_new()\n let m = map_insert(e, M, 5)\n let x: u64 = map_get(m, M)\n return x as i64;",
        5,
    ),
    (
        "i64_value",
        "let m: map<u64, i64> = map_insert(map_new(), 1, M)\n if map_get(m, 1) == -1 { return 7; }\n return 8;",
        7,
    ),
];

/// A literal beside a value of an `i64` element is computed with it: it stays refused, E2408.
const BESIDE_I64: &str =
    "let a: Vec<i64> = vec_push(vec_new(), 1)\n if vec_get(a, 0) < M { return 7; }\n return 8;";

fn large(body: &str) -> String {
    format!(
        "import std.vec;\nimport std.map;\nstruct Words {{ v: Vec<u64> }}\n\
         fn third(v: Vec<u64>) -> u64 {{ return vec_get(v, 0) / 3 % 1000; }}\n\
         fn main() -> i64 {{\n    {}\n}}\n",
        body.replace('M', LARGE)
    )
}

/// Each program gives its value in both builds, and `check` warns when `warns`.
fn large_words(cases: &[(&str, &str, i32)], warns: bool) {
    let mut wrong = Vec::new();
    for (name, body, want) in cases {
        // One scratch file for each program: the tests of this file run side by side.
        let (name, source) = (format!("large_{name}"), large(body));
        let (rc, out) = legs::check(T, &name, &source);
        if rc != 0 || out.contains("above the largest") != warns {
            wrong.push(format!("{name}: check {out}"));
            continue;
        }
        match legs::mlir_exit(T, &name, &source) {
            Some(status) if status != *want => wrong.push(format!("{name}: {status}, not {want}")),
            _ => {}
        }
        match legs::native(T, &name, &source) {
            Native::Ran(status) if status != *want => {
                wrong.push(format!("{name}: native {status}, not {want}"));
            }
            Native::Failed(why) => wrong.push(format!("{name}: native {why}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[test]
fn a_list_and_a_map_of_u64_take_the_largest_number() {
    large_words(LARGE_WORDS, false);
}

#[test]
fn a_place_of_another_integer_type_keeps_the_low_bits_and_warns() {
    large_words(CUT_WORDS, true);
    // A push into a new list of a narrow type does not cut yet, whatever the literal: the value
    // is not pinned here, only the warning.
    let narrow = "let a: Vec<u32> = vec_push(vec_new(), M)\n return 0;";
    let (rc, out) = legs::check(T, "large_u32_list", &large(narrow));
    assert!(
        rc == 0 && out.contains("above the largest `u32`"),
        "{rc} {out}"
    );
    let (rc, out) = legs::check(T, "large_beside_i64", &large(BESIDE_I64));
    assert!(rc == 1 && out.contains("E2408"), "{rc} {out}");
}
