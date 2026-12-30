// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name without a written type calculates in the type of the value that it holds, whichever way
//! it gets that value: 19 ways, each with seven integer types and eight calculations.
//!
//! The expected numbers are made here, from the width and the sign of the type.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test name_without_a_type_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::printed_text;

/// The type, its bits, its sign and the value that `x` holds.
type Of = (&'static str, u32, bool, i128);

const TYPES: [Of; 7] = [
    ("i8", 8, true, 100),
    ("u8", 8, false, 200),
    ("i16", 16, true, 30_000),
    ("u16", 16, false, 60_000),
    ("i32", 32, true, 2_000_000_000),
    ("u32", 32, false, 4_000_000_000),
    ("u64", 64, false, 3),
];

/// What a function does with `x`, in the order of [`numbers`].
const PRINTS: &str = "print(x * x); print(x + 200); print(x * 3 / 2); print(x << 4); \
                      print((x - 201) / 2); print(-x); print(x + x); \
                      print(if x - 201 > 5 { 1 } else { 0 });";

fn numbers((_, bits, signed, x): Of) -> Vec<i128> {
    let cut = |n: i128| {
        let low = n.rem_euclid(1 << bits);
        let below = signed && low >= 1 << (bits - 1);
        if below { low - (1 << bits) } else { low }
    };
    let less = cut(x - 201);
    vec![
        cut(x * x),
        cut(x + 200),
        cut(x * 3) / 2,
        cut(x << 4),
        less / 2,
        cut(-x),
        cut(x + x),
        i128::from(less > 5),
    ]
}

/// `declarations` and `body` hold `$T` for the type, `$V` for the value, `$P` for the prints and `#`
/// for the end of a name.
fn way(name: &str, declarations: &str, body: &str) {
    way_as(name, declarations, body, |of| of);
}

/// [`way`] where `x` calculates in the type that `held` gives.
fn way_as(name: &str, declarations: &str, body: &str, held: fn(Of) -> Of) {
    let mut functions = String::new();
    let mut calls = String::new();
    let mut expected = Vec::new();
    for of in TYPES {
        let (ty, _, _, value) = of;
        let fill = |text: &str| {
            text.replace("#", &format!("_{ty}"))
                .replace("$T", ty)
                .replace("$V", &value.to_string())
                .replace("$P", PRINTS)
        };
        functions += &fill(declarations);
        functions += &fill(&format!("\nfn run#() {{ {body} }}\n"));
        calls += &fill("run#(); ");
        expected.extend(numbers(held(of)).iter().map(ToString::to_string));
    }
    let main = format!("{functions}\nfn score() -> i64 {{ {calls}return 1; }}\n");
    let Some(text) = printed_text(&format!("untyped_{name}"), &main) else {
        return;
    };
    let printed: Vec<&str> = text.split_whitespace().collect();
    assert_eq!(printed.len(), 8 * TYPES.len(), "{name}: {text}");
    for (at, (is, want)) in printed.iter().zip(&expected).enumerate() {
        let (ty, ..) = TYPES[at / 8];
        assert_eq!(is, want, "{name}, {ty}, calculation {}\n{main}", at % 8);
    }
}

const GIVES: &str = "fn g#() -> $T { return $V; }";

#[test]
fn a_let_has_the_type_of_its_value() {
    way("call", GIVES, "let x = g#(); $P");
    way("cast", "", "let x = $V as $T; $P");
    way("copy", "", "let y: $T = $V; let x = y; $P");
    way("constant", "const K#: $T = $V;", "let x = K#; $P");
    way(
        "branch",
        GIVES,
        "let x = if g#() > 0 { g#() } else { g#() }; $P",
    );
    way("assigned", GIVES, "let mut x = g#(); x = x + 0; $P");
}

#[test]
fn a_part_of_a_value_has_its_type() {
    way(
        "element",
        "",
        "let v: array<$T> = [$V, 1]; let x = v[0]; $P",
    );
    way(
        "field",
        "struct S# { a: $T }",
        "let s = S# { a: $V }; let x = s.a; $P",
    );
    way("part", "", "let p: ($T, i64) = ($V, 1); let x = p.0; $P");
    way(
        "taken_apart",
        "fn g#() -> ($T, i64) { return ($V, 1); }",
        "let (x, z) = g#(); $P",
    );
    way(
        "record_pattern",
        "struct S# { a: $T }",
        "let s = S# { a: $V }; let S# { a: x } = s; $P",
    );
}

/// `vec_get` and `map_get` give an `i64`, which holds each value of a narrower type, until release
/// 0.11 gives the type of the element or of the value; a `u64` is one now.
#[test]
fn what_std_gives_back_is_an_i64_or_a_u64() {
    let held = |of: Of| match of {
        ("u64", ..) => of,
        (_, _, _, value) => ("i64", 64, true, value),
    };
    way_as(
        "vec_get",
        "",
        "let mut v: Vec<$T> = vec_new(); v = vec_push(v, $V); let x = vec_get(v, 0); $P",
        held,
    );
    way_as(
        "map_get",
        "",
        "let mut m: map<i64, $T> = map_new(); m = map_insert(m, 1, $V); \
         let x = map_get(m, 1); $P",
        held,
    );
}

const MAY_GIVE: &str = "fn g#() -> Option<$T> { return Some($V); }";

#[test]
fn a_name_in_a_pattern_or_a_loop_has_the_type_of_the_part() {
    way(
        "payload",
        MAY_GIVE,
        "match g#() { Some(x) => { $P } None => {} }",
    );
    way("unwrapped", MAY_GIVE, "let x = g#().unwrap(); $P");
    way(
        "own_payload",
        "enum E# { A($T), B }",
        "let e = E#::A($V); match e { E#::A(x) => { $P } E#::B => {} }",
    );
    way("round", "", "let v: array<$T> = [$V]; for x in v { $P }");
}

#[test]
fn a_parameter_and_the_result_of_a_generic_function_keep_the_type() {
    way("parameter", "fn w#(x: $T) { $P }", "w#($V);");
    way(
        "generic",
        "fn id#<A>(a: A) -> A { return a; }\nfn g#() -> $T { return $V; }",
        "let x = id#(g#()); $P",
    );
}
