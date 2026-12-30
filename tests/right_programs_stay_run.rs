// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A rule that refuses a wrong program must not refuse a right one beside it: a local value
//! that has the name of a float, of an alias, of an inner enum or of a C function, a method
//! that only a function of the program can take, and a number that is cut to its width.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test right_programs_stay_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, project_parity};

const T: &str = "right_programs_stay_run";

/// `(case, items with a fn score, the value)`: the same value on the build and in `mindc test`.
const BOTH: &[(&str, &str, i64)] = &[
    // Mutant: the loop variable keeps the class of the outer name.
    (
        "a_loop_variable_hides_a_float",
        "fn score() -> i64 {\n    let a: f64 = 6.0\n    let ok: f64 = 2.0\n    \
         let mut r: i64 = (a as i64) - 6 + (ok as i64) - 2\n    for a in 0..4 { r = r | a }\n    \
         let w: array<i64> = [4, 8]\n    for a in w { r = r | a }\n    \
         let b: array<bool> = [false, true]\n    for ok in b { if !ok { r = r + 16 } }\n    \
         for ok in b { if ok && true { r = r + 32 } }\n    for a in 0..2 { r = r + a * 1 }\n    \
         return r\n}\n",
        64,
    ),
    // Mutant: the two declarations of one name stay in the alias table.
    (
        "aliases_of_two_modules",
        "module p { type T = U\n    struct U { x: i64 }\n    \
         pub fn f() -> i64 { let a: T = U { x: 4 }\n    return a.x } }\n\
         module q { type U = T\n    struct T { x: i64 } }\n\
         fn score() -> i64 { return f() }\n",
        4,
    ),
    (
        "an_alias_and_a_struct_of_one_name",
        "type Node = Node\nstruct Node { x: i64 }\n\
         fn score() -> i64 { let n: Node = Node { x: 4 }\n    return n.x }\n",
        4,
    ),
    // Mutant: each name with the text of the inner enum is a use of it.
    (
        "a_local_with_the_name_of_an_inner_enum",
        "fn score() -> i64 { enum Kind { A, B }\n    let Kind: i64 = 5\n    return Kind }\n",
        5,
    ),
    // Mutant: the own names of the module are collected from one function only.
    (
        "a_parameter_with_the_name_of_a_c_function",
        "extern \"C\" { fn lseek(fd: i32, off: i64, whence: i32) -> i64; }\n\
         fn other(lseek: i64) -> i64 { return lseek; }\n\
         fn score() -> i64 { return other(7); }\n",
        7,
    ),
];

/// A method that only the function of the program can take; the method of the language beside it
/// stays the one of the language.
// Mutant: the method is typed as the call but not written as the call.
const OWN_METHODS: &[(&str, &str, i64)] = &[
    (
        "len_with_an_argument",
        "fn vec_len(v: array<i64>, k: i64) -> i64 { return 3 + k }\n\
         fn score() -> i64 { let v: array<i64> = [1, 2]\n    return v.len(3) * 10 + v.len() }\n",
        62,
    ),
    (
        "len_of_a_vec_record",
        "fn vec_len(v: Vec<i64>, k: i64) -> i64 { return 3 + k }\n\
         fn score() -> i64 { let v: Vec<i64> = vec_new()\n    let r: i64 = v.len(3)\n    return r }\n",
        6,
    ),
    (
        "an_own_type_with_the_name_of_the_text",
        "struct String { n: i64 }\nfn string_len(s: String) -> i64 { return s.n }\n\
         fn score() -> i64 { let s = String { n: 9 }\n    return String.len(s) }\n",
        9,
    ),
    (
        "len_of_a_text",
        "fn string_len(s: string, k: i64) -> i64 { return 3 + k }\n\
         fn score() -> i64 { let s: string = \"ab\"\n    return s.len(3) }\n",
        6,
    ),
    (
        "len_of_a_plain_vec",
        "fn vec_len(v: Vec, k: i64) -> i64 { return 3 + k }\n\
         fn score() -> i64 { let v: Vec = vec_push(vec_new(), 9)\n    return v.len(3) }\n",
        6,
    ),
    (
        "get_without_an_argument",
        "fn vec_get(v: array<i64>) -> i64 { return 6 }\n\
         fn score() -> i64 { let v: array<i64> = [77, 2]\n    return v.get() }\n",
        6,
    ),
    (
        "get_with_two_arguments",
        "fn vec_get(v: array<i64>, i: i64, d: i64) -> i64 { return i + d + 2 }\n\
         fn score() -> i64 { let v: array<i64> = [1, 2]\n    return v.get(1, 3) }\n",
        6,
    ),
    (
        "map_get_with_a_default",
        "fn map_get(m: map<i64, i64>, k: i64, d: i64) -> i64 { return d }\n\
         fn score() -> i64 { let m: map<i64, i64> = map_new()\n    return m.get(5, 9) }\n",
        9,
    ),
];

/// `mindc test` reads no set literal, so this one is built only.
const BUILT_ONLY: &[(&str, &str, i64)] = &[
    (
        "set_len_with_an_argument",
        "fn set_len(s: set<i64>, k: i64) -> i64 { return k }\n\
         fn score() -> i64 { let s: set<i64> = {1}\n    return s.len(6) }\n",
        6,
    ),
    // It does not know the name of an own type yet either, as in 0.10.6.
    (
        "print_of_a_call_by_the_name_of_a_type",
        "struct Text { n: i64 }\nfn text_len(s: Text) -> i64 { return s.n }\n\
         fn score() -> i64 { let s = Text { n: 9 }\n    print(Text.len(s))\n    return Text.len(s) }\n",
        9,
    ),
];

/// A literal above the largest number of a tensor element is cut, as the other places cut it.
const CUT: &[(&str, &str, i64)] = &[
    (
        "bits_of_an_i32_element",
        "fn score() -> i64 { let t: tensor<i32[2]> = [0xFFFFFFFF, 1]\n    \
         if t[0] == -1 { return 1 }\n    return 0 }\n",
        1,
    ),
    (
        "above_an_i32_element",
        "fn score() -> i64 { let t: tensor<i32[2]> = [2, 4294967299]\n    return t[1] as i64 }\n",
        3,
    ),
    (
        "above_a_u8_element",
        "fn score() -> i64 { let t: tensor<u8[2]> = [2, 300]\n    return t[1] as i64 }\n",
        44,
    ),
];

/// A tensor element takes the bits that a radix literal writes, and its largest number.
const ELEMENTS: &[(&str, &str, i64)] = &[
    (
        "largest_of_a_u8_element",
        "fn score() -> i64 { let t: tensor<u8[2]> = [2, 255]\n    return t[1] as i64 }\n",
        255,
    ),
    // The status has 8 bits: the program compares the element.
    (
        "a_u8_element_has_8_bits",
        "fn score() -> i64 { let t: tensor<u8[2]> = [2, 300]\n    \
         if t[1] as i64 == 44 { return 1 }\n    return 2 }\n",
        1,
    ),
    (
        "an_i8_element_has_its_sign",
        "fn score() -> i64 { let t: tensor<i8[3]> = [200, 0xFF, -129]\n    \
         if t[0] as i64 == -56 && t[1] as i64 == -1 && t[2] as i64 == 127 { return 1 }\n    return 2 }\n",
        1,
    ),
    (
        "a_u32_element_has_32_bits",
        "fn score() -> i64 { let t: tensor<u32[2]> = [4294967299, -1]\n    \
         if t[0] as i64 == 3 && t[1] as i64 == 4294967295 { return 1 }\n    return 2 }\n",
        1,
    ),
];

/// An inner `enum` that says what its type says, built.
const INNER_ENUMS: &[(&str, &str, i64)] = &[
    // Mutant: only a copy with each variant passes.
    (
        "the_first_variants_of_the_type",
        "enum Color { Red, Green, Blue }\nfn f() -> i64 {\n    enum Color { Red, Green }\n    \
         let c = Color::Green\n    match c { Color::Green => 2, _ => 1 }\n}\n\
         fn score() -> i64 { return f() }\n",
        2,
    ),
    // Mutant: the payloads are compared without their aliases.
    (
        "a_payload_spelled_by_an_alias",
        "type Id = i64\nenum Key { Num(i64), None }\nfn f() -> i64 {\n    enum Key { Num(Id), None }\n    \
         match Key::Num(5) { Key::Num(v) => v, Key::None => 1 }\n}\n\
         fn score() -> i64 { return f() }\n",
        5,
    ),
];

/// `(case, main, module, its text, the value)`: a name of an imported module, given on or
/// repeated in the file that imports it.
const IMPORTED: &[(&str, &str, &str, &str, i64)] = &[
    (
        "a_copy_of_an_imported_enum",
        "import colors\nfn f() -> i64 {\n    enum Color { Red, Green }\n    let c = Color::Green\n    \
         match c { Color::Red => 1, Color::Green => 2 }\n}\nfn score() -> i64 { return f() }\n",
        "colors",
        "pub enum Color { Red, Green }\n",
        2,
    ),
    // Mutant: a self alias is a cycle whatever the imports give.
    (
        "a_struct_given_on",
        "import geo\ntype Point = Point\nfn keep(p: Point) -> i64 { return p.x }\n\
         fn score() -> i64 { return keep(Point { x: 8 }) }\n",
        "geo",
        "pub struct Point { x: i64 }\n",
        8,
    ),
    (
        "an_alias_given_on",
        "import types\ntype Id = Id\nfn keep(x: Id) -> Id { return x }\n\
         fn score() -> i64 { return keep(5) }\n",
        "types",
        "pub type Id = i64\n",
        5,
    ),
];

#[test]
fn an_inner_enum_and_a_name_given_on_are_built() {
    for (case, src, want) in INNER_ENUMS {
        project_parity::assert_build(case, src, &[], *want);
    }
    for (case, main, module, text, want) in IMPORTED {
        project_parity::assert_build(case, main, &[(module, text)], *want);
    }
}

#[test]
fn a_right_program_has_its_value_on_both_engines() {
    for (case, src, want) in BOTH {
        project_parity::assert_both(case, src, &[], *want);
    }
}

#[test]
fn a_method_of_the_program_and_a_cut_number_have_their_values() {
    for (case, src, want) in OWN_METHODS.iter().chain(CUT).chain(ELEMENTS) {
        project_parity::assert_both(case, src, &[], *want);
    }
    for (case, src, want) in BUILT_ONLY {
        project_parity::assert_build(case, src, &[], *want);
    }
}

/// The warning names the number; a number that writes its bits has none.
#[test]
fn a_number_above_its_element_is_named() {
    let (status, out) = legs::check(T, "warned", CUT[2].1);
    assert_eq!(status, 0, "{out}");
    assert!(out.contains("above the largest `u8`"), "{out}");
    let (status, out) = legs::check(T, "warned_i32", CUT[1].1);
    assert_eq!(status, 0, "{out}");
    assert!(out.contains("above the largest `i32`"), "{out}");
    let (status, out) = legs::check(T, "bits", CUT[0].1);
    assert_eq!(status, 0, "{out}");
    assert!(!out.contains("above the largest"), "{out}");
}

/// The warning names the number with its cast, and the release that refuses it.
#[test]
fn a_number_outside_of_its_element_waits_for_its_refusal() {
    for (case, ty, number) in [("u8", "u8", "300"), ("i32", "i32", "4294967299")] {
        let src = format!(
            "fn score() -> i64 {{ let t: tensor<{ty}[2]> = [2, {number}]\n    return 0 }}\n"
        );
        let (status, out) = legs::check(T, &format!("{case}_waits"), &src);
        let named = out.contains(&format!("`{number} as {ty}`"));
        let waits = out.contains("release 0.11 refuses it (E2408)");
        assert!(status == 0 && named && waits, "{out}");
    }
    let (status, out) = legs::check(T, "bits_waits", CUT[0].1);
    assert!(status == 0 && !out.contains("E2408"), "{out}");
}

/// The neighbours that stay refused, with their codes.
#[test]
fn the_wrong_programs_beside_them_stay_refused() {
    let rows = [
        (
            "a_float_in_a_bit_operator",
            "fn score() -> i64 { let a: f64 = 6.0\n    for i in 0..4 { let r: i64 = a | i }\n    \
             return 0 }\n",
            "E2013",
        ),
        (
            "an_alias_in_an_array_of_itself",
            "type A = [B; 2]\ntype B = A\nfn score() -> i64 { let x: A = [1, 2]\n    return 4 }\n",
            "is defined through itself",
        ),
        (
            "an_alias_in_an_option_of_itself",
            "type A = Option<B>\ntype B = A\nfn score() -> i64 { let x: A = None\n    return 4 }\n",
            "is defined through itself",
        ),
        (
            "an_inner_enum_that_is_used",
            "fn score() -> i64 { enum Kind { A, B }\n    let x = Kind::B\n    return 0 }\n",
            "E2330",
        ),
        (
            "an_inner_enum_in_another_order",
            "enum Color { Red, Green }\nfn f() -> i64 {\n    enum Color { Green, Red }\n    \
             return (Color::Green as i64) + 3\n}\nfn score() -> i64 { return f() }\n",
            "E2330",
        ),
        (
            "an_alias_of_itself_alone",
            "type A = A\nfn f(x: A) -> i64 { return x }\nfn score() -> i64 { return f(5) }\n",
            "is defined through itself",
        ),
        (
            "a_c_call_with_too_few_arguments",
            "extern \"C\" { fn lseek(fd: i32, off: i64, whence: i32) -> i64; }\n\
             fn other(lseek: i64) -> i64 { return lseek; }\n\
             fn score() -> i64 { return lseek(-1, 0) + other(1); }\n",
            "E2005",
        ),
    ];
    for (case, src, needle) in rows {
        project_parity::assert_refused(case, src, &[], &[needle]);
    }
}

/// A path call that has the name of a C function is not called a wrong C call.
#[test]
fn a_path_call_with_the_name_of_a_c_function_says_so() {
    let dep = "pub fn write(x: i64) -> i64 { return x + 1; }\n";
    let main = "import dep;\nextern \"C\" { fn write(fd: i32, p: i64, n: i64) -> i64; }\n\
                fn score() -> i64 { return dep.write(4); }\n";
    project_parity::assert_refused("a_path_call", main, &[("dep", dep)], &["have one name"]);
}
