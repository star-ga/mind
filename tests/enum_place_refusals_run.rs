// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An enum with written numbers runs as the place of its variant, and a cast gives the number. An
//! integer that can be the one or the other meets no variant: the program is refused, by
//! `mindc check`, by both builds and by `mindc test`. `match_value_forms_run` holds what runs.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test enum_place_refusals_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_wrong_program};

const GAPS: &str = "enum C { A = 10, B = 300, D = 70000 }\n";
const PICK: &str = "fn pick(k: i64) -> i64 { \
                    return match k { C::A => 1, C::B => 2, C::D => 3, _ => 9 }; }\n";

#[test]
fn an_integer_that_may_be_the_place_of_a_variant_is_refused() {
    let rows = [
        // The parameter gets the place of `B`, and a pattern there would read a number.
        (
            "place_in_a_parameter",
            "let v = vec_push(vec_new(), C::B); return pick(vec_get(v, 0));",
        ),
        // The list has a place and a number.
        (
            "place_and_number",
            "let v = vec_push(vec_push(vec_new(), C::B), C::D as i64); \
             return match vec_get(v, 1) { C::D => 3, _ => 9 };",
        ),
        (
            "place_and_number_by_a_name",
            "let n = C::D as i64; let v = vec_push(vec_push(vec_new(), C::B), n); \
             return match vec_get(v, 1) { C::D => 3, _ => 9 };",
        ),
        (
            "number_in_a_typed_list",
            "let n = C::D as i64; let v: Vec<C> = vec_push(vec_new(), n); \
             return match vec_get(v, 0) { C::D => 3, _ => 9 };",
        ),
        // The name has the place first, and then the number.
        (
            "place_then_number",
            "let v = vec_push(vec_new(), C::B); let mut k: i64 = vec_get(v, 0); k = C::D as i64; \
             return match k { C::D => 3, _ => 9 };",
        ),
        (
            "number_or_place",
            "let v = vec_push(vec_new(), C::B); let t: i64 = vec_len(v); \
             let k = if t > 5 { vec_get(v, 0) } else { C::D as i64 }; \
             return match k { C::D => 3, _ => 9 };",
        ),
        // The list with a type goes on as one without.
        (
            "place_out_of_a_typed_list",
            "let v: Vec<C> = vec_push(vec_new(), C::B); let w: Vec = v; let k = vec_get(w, 0); \
             return pick(k);",
        ),
    ];
    for (stem, body) in rows {
        let main = format!("import std.vec;\n{GAPS}{PICK}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[], "E2001");
    }
    let small = "let k: u8 = 10; return match k { C::A => 1, C::B => 2, _ => 9 };";
    let small = format!("{GAPS}fn score() -> i64 {{ {small} }}");
    assert_wrong_program("number_over_the_type", &small, &[], "E2001");
}

/// Raw memory holds the place of a variant, and a generic function has one body for a number and
/// for a variant: no form reads the one for the other.
#[test]
fn a_place_that_leaves_another_way_is_refused() {
    let arms = "{ C::A => 1, C::B => 2, C::D => 3, _ => 9 }";
    let number = "return f(C::B as i64);";
    let rows = [
        (
            "loaded_from_a_record",
            "struct S { a: i64, c: C }\n".to_string(),
            format!(
                "let s = S {{ a: 1, c: C::B }}; let p = s as i64; \
                 let k: i64 = __mind_load_i64(p + 8); return match k {arms};"
            ),
            "E2001",
        ),
        (
            "loaded_narrow",
            String::new(),
            format!(
                "let p = __mind_alloc(8); __mind_store_i32(p, C::B); \
                 let k: i64 = __mind_load_i32(p); return match k {arms};"
            ),
            "E2001",
        ),
        (
            "stored_narrow_beside_a_number",
            String::new(),
            format!(
                "let n = C::A as i64; let v = vec_push(vec_new(), n); \
                 __mind_store_i32(vec_addr(v), C::B); return match vec_get(v, 0) {arms};"
            ),
            "E2001",
        ),
        (
            "generic_match",
            format!("fn f<T>(k: T) -> i64 {{ return match k {arms}; }}\n"),
            number.to_string(),
            "E2001",
        ),
        (
            "generic_let",
            format!("fn f<T>(k: T) -> i64 {{ let c: C = k; return match c {arms}; }}\n"),
            number.to_string(),
            "E2001",
        ),
        (
            "generic_compared",
            "fn f<T>(k: T) -> i64 { if k == C::B { return 5; } return 6; }\n".to_string(),
            number.to_string(),
            "E2004",
        ),
        (
            "numbers_compared_in_a_loop",
            "fn f(l: Vec) -> i64 { let mut r: i64 = 0; \
             for x in l { if x == C::D { r = r + 1; } } return r; }\n"
                .to_string(),
            "return f(vec_push(vec_new(), C::D as i64));".to_string(),
            "E2004",
        ),
        (
            "number_of_a_loop_in_a_place",
            String::new(),
            format!(
                "let l = vec_push(vec_new(), C::B as i64); let mut r: i64 = 0; \
                 for x in l {{ let c: C = x; r = match c {arms}; }} return r;"
            ),
            "E2001",
        ),
        (
            "loop_over_places_beside_a_number",
            String::new(),
            format!(
                "let l = vec_push(vec_new(), C::B); let mut r = C::A as i64; \
                 for x in l {{ r = match x {arms}; }} return r;"
            ),
            "E2001",
        ),
        (
            "one_reader_of_places_and_numbers",
            format!("fn f(h: Vec) -> i64 {{ return match vec_get(h, 0) {arms}; }}\n"),
            "let v: Vec<C> = vec_push(vec_new(), C::B); let mut w: Vec<i64> = vec_new(); \
             w.push(C::D as i64); return f(v) * 10 + f(w);"
                .to_string(),
            "E2001",
        ),
    ];
    for (stem, head, body, code) in rows {
        let main = format!("import std.vec;\n{GAPS}{head}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[], code);
    }
}

/// A store of 32 bits into a list keeps the place of the variant, as `vec_push` does.
#[test]
fn a_variant_that_is_stored_narrow_into_a_list_is_read_as_itself() {
    let main = format!(
        "import std.vec;\n{GAPS}fn score() -> i64 {{ let v = vec_push(vec_new(), 0); \
         __mind_store_i32(vec_addr(v), C::B); \
         return match vec_get(v, 0) {{ C::A => 1, C::B => 2, C::D => 3, _ => 9 }}; }}"
    );
    assert_build("stored_narrow_into_a_list", &main, &[], 2);
}

/// A text in one list makes the read of each other list a value that may be a text. What is
/// declared as an integer meets the written number there too, and never the place.
#[test]
fn a_list_of_texts_does_not_make_a_number_a_place() {
    let arms = "{ C::A => 1, C::B => 2, C::D => 3, _ => 9 }";
    let rows = [
        ("read", format!("return match vec_get(codes, 0) {arms};")),
        (
            "name",
            format!("let k = vec_get(codes, 0); return match k {arms};"),
        ),
        (
            "typed",
            format!("let k: i64 = vec_get(codes, 0); return match k {arms};"),
        ),
        (
            "again",
            format!("let k = vec_get(codes, 0); let j = k; return match j {arms};"),
        ),
        ("given", "return pick(vec_get(codes, 0));".to_string()),
        (
            "field",
            format!("let s = S {{ k: vec_get(codes, 0) }}; return match s.k {arms};"),
        ),
        ("method", format!("return match codes.get(0) {arms};")),
        (
            "method_name",
            format!("let k = codes.get(0); return match k {arms};"),
        ),
    ];
    for (stem, body) in rows {
        let main = format!(
            "import std.vec;\n{GAPS}{PICK}struct S {{ k: i64 }}\nfn score() -> i64 {{ \
             let names = vec_push(vec_new(), \"abc\"); \
             let codes = vec_push(vec_new(), C::B as i64); {body} }}"
        );
        assert_build(&format!("beside_texts_{stem}"), &main, &[], 2);
    }
    let main = format!(
        "import std.vec;\n{GAPS}fn score() -> i64 {{ let names = vec_push(vec_new(), \"abc\"); \
         let codes = vec_push(vec_new(), C::B); return match codes.get(0) {arms}; }}"
    );
    assert_build("beside_texts_method_place", &main, &[], 2);
}

const OPS: &str = "import std.vec;\nimport std.map;\n\
                   enum Op { Push = 1, Add = 2, Mul = 3, Halt = 9 }\n";

/// Integers stand in a list or a map whose type names no element, and the variants only in lists
/// with a type: what is read out of the first one is a number and no place.
#[test]
fn a_number_out_of_a_list_beside_a_list_of_variants_is_refused() {
    let list =
        "let ops: array<Op> = [Op::Halt, Op::Add]; let mut w = vec_new(); w = vec_push(w, 9);";
    let rows = [
        (
            "number_matched",
            String::new(),
            format!("{list} return match vec_get(w, 0) {{ Op::Halt => 1, Op::Add => 2, _ => 3 }};"),
        ),
        (
            "number_compared",
            String::new(),
            format!("{list} if vec_get(w, 0) == Op::Halt {{ return 1; }} return 3;"),
        ),
        (
            "number_in_a_let",
            String::new(),
            format!(
                "{list} let o: Op = vec_get(w, 0); \
                 return match o {{ Op::Halt => 1, _ => 3 }};"
            ),
        ),
        (
            "number_out_of_a_map",
            String::new(),
            "let ops: array<Op> = [Op::Halt, Op::Add]; let mut m = map_new(); m = map_insert(m, 0, 9); \
             return match map_get(m, 0) { Op::Halt => 1, Op::Add => 2, _ => 3 };"
                .to_string(),
        ),
        (
            "number_out_of_a_field",
            "struct Vm { code: i64, pc: i64 }\n\
             fn step(m: Vm) -> i64 { let op = vec_get(m.code, m.pc); \
             return match op { Op::Add => 5, Op::Halt => 1, _ => 3 }; }\n"
                .to_string(),
            format!("{list} return step(Vm {{ code: w, pc: 0 }});"),
        ),
    ];
    for (stem, head, body) in rows {
        let main = format!("{OPS}{head}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, &[], "type_check::E200");
    }
}

/// Beside a list of variants without a type, the pattern asks the written number: 9 is `Halt`.
/// Release 0.10.6 compared the place and gave 3.
#[test]
fn a_number_out_of_a_list_meets_the_variant_of_its_number() {
    let list = "let ops = [Op::Halt, Op::Add]; let mut w = vec_new(); w = vec_push(w, 9);";
    let arms = "{ Op::Halt => 1, Op::Add => 2, _ => 3 }";
    for (stem, body) in [
        ("list", format!("{list} return match vec_get(w, 0) {arms};")),
        (
            "map",
            format!(
                "let ops = [Op::Halt, Op::Add]; let mut m = map_new(); m = map_insert(m, 0, 9); \
                 return match map_get(m, 0) {arms};"
            ),
        ),
    ] {
        let main = format!("{OPS}fn score() -> i64 {{ {body} }}");
        assert_both(&format!("number_by_its_number_{stem}"), &main, &[], 1);
    }
}

/// The same reads stay the places of the variants where a variant goes into such a list too, and
/// where the type of the list says what it holds.
#[test]
fn a_variant_out_of_a_list_beside_a_list_of_numbers_is_itself() {
    let run = "fn run(code: i64) -> i64 { let mut stack = vec_new(); let mut pc = 0; \
               let mut r = 0; while pc < vec_len(code) { match vec_get(code, pc) { \
               Op::Push => { stack = vec_push(stack, 5); }, \
               Op::Add => { r = r + vec_get(stack, 0); }, Op::Halt => { r = r + 100; }, \
               _ => { r = 0 - 1; } } pc = pc + 1; } return r; }\n";
    let rows = [
        (
            "variants_pushed",
            run,
            "let mut c = vec_new(); c = vec_push(c, Op::Push); c = vec_push(c, Op::Add); \
             c = vec_push(c, Op::Halt); return run(c);",
            105,
        ),
        (
            "typed_list_given",
            run,
            "let ops = [Op::Push, Op::Add, Op::Halt]; return run(ops);",
            105,
        ),
        (
            "typed_list_in_a_field",
            "struct Vm { code: Vec, top: i64 }\n\
             fn step(m: Vm) -> i64 { let mut stack = vec_new(); stack = vec_push(stack, 7); \
             return match vec_get(m.code, 0) { Op::Halt => vec_get(stack, 0), _ => 3 }; }\n",
            "let ops: Vec<Op> = [Op::Halt, Op::Add]; return step(Vm { code: ops, top: 0 });",
            7,
        ),
        (
            "typed_list_read",
            "",
            "let ops = [Op::Halt, Op::Add]; let mut w = vec_new(); w = vec_push(w, 9); \
             let k: i64 = match vec_get(ops, 0) { Op::Halt => 1, _ => 3 }; \
             return k * 100 + vec_get(w, 0);",
            109,
        ),
        (
            "variant_in_a_map",
            "",
            "let mut m = map_new(); m = map_insert(m, 7, Op::Halt); let mut w = vec_new(); \
             w = vec_push(w, 9); return match map_get(m, 7) { Op::Halt => vec_get(w, 0), _ => 3 };",
            9,
        ),
    ];
    for (stem, head, body, value) in rows {
        let main = format!("{OPS}{head}fn score() -> i64 {{ {body} }}");
        assert_build(stem, &main, &[], value);
    }
}
