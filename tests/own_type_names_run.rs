// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type, enum or variant of the program with a name that the compiler uses itself is read
//! as the program's one.
//!
//! The lowering looked such a thing up by its bare name and found its own: a runtime mark, a
//! prelude type or the first enum of a table. The program built and gave another value
//! without a word.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test own_type_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::{legs, project_parity};

const T: &str = "own_type_names_run";

/// Build each program of `table`, run it, and report every exit status that is not the wanted one.
fn all_exit_as_wanted(table: &[(&str, &str, i32)]) {
    let mut wrong = Vec::new();
    for (case, source, want) in table {
        match legs::mlir_exit(T, case, source) {
            Some(status) if status != *want => wrong.push(format!("{case}: {status}, not {want}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// A struct of the program with the word that marked a collection of the compiler.
#[test]
fn a_struct_named_like_a_collection_mark_is_that_struct() {
    let mut wrong = Vec::new();
    for name in ["slice", "slice_mut", "vec", "map", "set", "bytes"] {
        let source = format!(
            "struct {name} {{ len: i64, step: i64 }}
fn size(s: {name}) -> i64 {{ s.len }}
fn main() -> i64 {{ size({name} {{ len: 4, step: 9 }}) }}
"
        );
        match legs::mlir_exit(T, &format!("struct_{name}"), &source) {
            Some(4) | None => {}
            Some(status) => wrong.push(format!("{name}: {status}, not 4")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The collections of the compiler keep their methods, also the ones that the lowering names
/// after the mark (`vec_cap`, `map_key_at`).
const COLLECTIONS: &[(&str, &str, i32)] = &[(
    "slice_array_map_and_set_methods",
    "fn first(s: &[i64]) -> i64 {
    s.get(0) + s.len()
}

fn main() -> i64 {
    let mut a: array<i64> = [];
    a.push(5);
    a.push(7);
    let mut m: map<i64, i64> = {};
    m.insert(9, 4);
    let mut t: set<i64> = {};
    t.add(3);
    let n: i64 = a.length + a.len + m.len + t.len;
    let k: i64 = m.key_at(0) + m.value_at(0);
    first(&a) + n + k + a.cap() - a.cap()
}
",
    26,
)];

#[test]
fn the_collections_of_the_compiler_keep_their_methods() {
    all_exit_as_wanted(COLLECTIONS);
}

/// An enum of the program named `Result` or `Option` replaces the built-in one as a whole.
const OWN_SUMS: &[(&str, &str, i32)] = &[
    (
        "a_fieldless_result_compares_by_its_variant",
        "enum Result { Pass, Fail }
fn probe() -> i64 {
    let a = Result::Pass;
    let b = Result::Pass;
    if a == b { 7 } else { 3 }
}
fn main() -> i64 { probe() }
",
        7,
    ),
    (
        "a_fieldless_option_compares_by_its_variant",
        "enum Option { Yes, No }
fn main() -> i64 {
    let a = Option::No;
    let b = Option::No;
    if a == b { 7 } else { 3 }
}
",
        7,
    ),
    (
        "an_own_result_declared_below_its_use",
        "fn probe(n: i64) -> i64 {
    let r = Result::Ok(n);
    match r { Result::Ok(v) => v + 1, Result::Err(e) => e }
}
enum Result { Ok(i64), Err(i64) }
fn main() -> i64 { probe(4) }
",
        5,
    ),
    (
        "a_program_with_an_own_option_that_also_writes_the_built_in_one",
        "enum Option { Just(i64), Nothing }
fn main() -> i64 {
    let a = Some(6);
    match a { Some(v) => v, None => 0 }
}
",
        6,
    ),
    (
        "the_built_in_sums_of_a_program_with_no_such_enum",
        "fn half(n: i64) -> Result<i64, i64> {
    if n % 2 == 0 { Ok(n / 2) } else { Err(n) }
}
fn pick(o: Option<i64>) -> i64 {
    match o { Some(v) => v, None => 1 }
}
fn main() -> i64 {
    let a: i64 = match half(8) { Ok(v) => v, Err(e) => e };
    a * 10 + pick(Some(2)) + pick(None)
}
",
        43,
    ),
];

#[test]
fn an_own_result_or_option_replaces_the_built_in_one() {
    all_exit_as_wanted(OWN_SUMS);
}

/// A function of the program with the name of a variant is what the bare call calls.
const OWN_FUNCTIONS: &[(&str, &str, i32)] = &[
    (
        "a_function_with_the_name_of_an_own_variant",
        "enum Shape { Circle(i64), Empty }
fn Circle(r: i64) -> i64 { return r * 3; }
fn probe() -> i64 {
    return Circle(5);
}
fn main() -> i64 { probe() }
",
        15,
    ),
    (
        "a_function_with_the_name_of_a_built_in_variant",
        "fn Some(x: i64) -> i64 { return x + 2; }
fn main() -> i64 { return Some(40); }
",
        42,
    ),
    (
        "a_string_from_a_function_named_ok_compares_by_its_bytes",
        "fn Ok(n: i64) -> string { \"abc\" }
fn main() -> i64 {
    if Ok(1) == \"abc\" { 7 } else { 3 }
}
",
        7,
    ),
    (
        "the_variant_with_its_enum_and_a_function_of_the_same_name",
        "enum Shape { Circle(i64), Empty }
fn Circle(r: i64) -> i64 { r * 3 }
fn area(s: Shape) -> i64 {
    match s { Shape::Circle(r) => r, Shape::Empty => 0 }
}
fn main() -> i64 { area(Shape::Circle(4)) + Circle(5) }
",
        19,
    ),
    (
        "a_bare_variant_that_no_function_names",
        "enum Shape { Circle(i64), Empty }
fn area(s: Shape) -> i64 {
    match s { Shape::Circle(r) => r, Shape::Empty => 0 }
}
fn main() -> i64 { area(Circle(2)) }
",
        2,
    ),
];

#[test]
fn a_function_of_the_program_wins_the_bare_name() {
    all_exit_as_wanted(OWN_FUNCTIONS);
}

/// A struct of the program named `String` is that struct. One with the fields of the std
/// record is still a string.
const OWN_STRING: &[(&str, &str, i32)] = &[
    (
        "an_own_string_struct_is_not_compared_by_text",
        "struct String { id: i64, n: i64 }
fn probe() -> i64 {
    let a: String = String { id: 1, n: 0 };
    let b: String = String { id: 2, n: 0 };
    if a as i64 == b as i64 { return 7; }
    return 9;
}
fn main() -> i64 { probe() }
",
        9,
    ),
    (
        "a_string_declared_with_the_std_fields_compares_by_bytes",
        "struct String { addr: i64, len: i64, cap: i64 }
fn main() -> i64 {
    let a: String = \"ab\";
    let b: String = \"ab\";
    if a == b { 7 } else { 3 }
}
",
        7,
    ),
];

#[test]
fn an_own_string_struct_is_a_struct() {
    all_exit_as_wanted(OWN_STRING);
    // `==` on two records of the program is refused: it never compares them by text.
    let by_name = OWN_STRING[0]
        .1
        .replace("a as i64 == b as i64", "a == b")
        .replace("fn main()", "fn score()");
    project_parity::assert_refused("own_string_equality", &by_name, &[], &["E2005"]);
}

/// A variant named `Ok` of an enum of the program has the types of its declaration.
const OWN_PAYLOADS: &[(&str, &str, i32)] = &[
    (
        "a_u8_payload_of_an_own_variant_named_ok",
        "enum Res { Ok(u8), Err(i64) }
fn probe() -> i64 {
    let r = Res::Ok(200);
    let n: i64 = match r {
        Res::Ok(v) => {
            let w = v + 100;
            ((w + 240) / 4) as i64
        },
        Res::Err(e) => e,
    };
    return n;
}
fn main() -> i64 { probe() }
",
        7,
    ),
    (
        "a_u8_payload_of_a_bare_arm_of_an_own_enum",
        "enum Res { Ok(u8), Err(i64) }
fn main() -> i64 { match Res::Ok(200) { Ok(v) => ((v + 100 + 240) / 4) as i64, Err(e) => e } }
",
        7,
    ),
    (
        "a_u8_payload_of_an_own_result",
        "enum Result { Ok(u8), Err(i64) }
fn main() -> i64 {
    let r = Result::Ok(200);
    match r {
        Result::Ok(v) => { let w = v + 100; ((w + 240) / 4) as i64 },
        Result::Err(e) => e,
    }
}
",
        7,
    ),
    (
        "a_u8_payload_of_the_built_in_result",
        "fn f() -> Result<u8, i64> { Ok(200) }
fn main() -> i64 {
    match f() {
        Ok(v) => { let w = v + 100; ((w + 240) / 4) as i64 },
        Err(e) => e,
    }
}
",
        7,
    ),
];

#[test]
fn an_own_variant_named_like_a_built_in_one_has_its_declared_types() {
    all_exit_as_wanted(OWN_PAYLOADS);
}

/// The module blocks of one file share one namespace. A block that reads its own constant of a
/// name that a later block declares again is refused, not given the later value.
#[test]
fn a_constant_that_another_module_block_replaces_is_refused() {
    let src = "module a { const K: i64 = 1; pub fn fa() -> i64 { K } }
module b { const K: i64 = 2; pub fn fb() -> i64 { K } }
fn score() -> i64 {
    fa() * 10 + fb()
}
";
    let needles = ["E2035", "rename one declaration"];
    project_parity::assert_refused("const_of_two_blocks", src, &[], &needles);
}

/// Two enums of one name get tags that are not their ordinals: a cast of one is refused.
#[test]
fn a_cast_of_an_enum_that_two_module_blocks_declare_is_refused() {
    let src = "module a { enum E { P, Q } pub fn fa() -> i64 { E::Q as i64 } }
module b { enum E { Q, P } pub fn fb() -> i64 { let e = E::Q; e as i64 } }
fn score() -> i64 { fa() * 10 + fb() }
";
    let needles = ["E2035", "rename one declaration"];
    project_parity::assert_refused("enum_of_two_blocks", src, &[], &needles);
}

/// The same value twice, or a constant that only the last block reads, is one constant. A cast
/// of a number beside two enums of one name is that number.
const ONE_CONSTANT: &[(&str, &str, i32)] = &[
    (
        "constants_that_agree_or_are_not_read_stay",
        "module a { const K: i64 = 2; const L: i64 = 9; pub fn fa() -> i64 { K } }
module b { const K: i64 = 2; const L: i64 = 5; pub fn fb() -> i64 { K * 10 + L } }
fn main() -> i64 { fa() + fb() }
",
        27,
    ),
    (
        "a_number_beside_two_enums_of_one_name",
        "module a { enum E { P, Q } pub fn fa() -> i64 { match E::Q { E::P => 1, E::Q => 2 } } }
module b { enum E { Q, P } pub fn fb(n: i64) -> i64 { let k = n + 1; (k as i32) as i64 } }
fn main() -> i64 { fa() + fb(3) }
",
        6,
    ),
];

#[test]
fn constants_that_agree_stay() {
    all_exit_as_wanted(ONE_CONSTANT);
}

/// The last `enum` of a name gives the numbers: a cast in the last block is right, and one beside
/// an `enum` with the same variants too. The exit status holds 8 bits, so the program compares.
const ONE_ENUM: &[(&str, &str, i32)] = &[
    (
        "the_last_block_casts_its_own_enum",
        "module a { enum E { P, Q } pub fn fa() -> i64 { match E::Q { E::P => 1, E::Q => 2 } } }
module b { enum E { Q, P } pub fn fb() -> i64 { let e = E::P; e as i64 } }
fn main() -> i64 { if fa() * 10 + fb() == 21 { 1 } else { 0 } }
",
        1,
    ),
    (
        "two_enums_with_the_same_variants",
        "module a { enum E { P, Q } pub fn fa() -> i64 { E::Q as i64 } }
module b { enum E { P, Q } pub fn fb() -> i64 { let e = E::Q; e as i64 } }
fn main() -> i64 { if fa() * 10 + fb() == 11 { 1 } else { 0 } }
",
        1,
    ),
];

#[test]
fn a_cast_beside_a_second_enum_of_the_name_stays() {
    all_exit_as_wanted(ONE_ENUM);
}
