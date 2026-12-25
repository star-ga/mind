// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `u64` that goes into a signed place of 8, 16 or 32 bits keeps the low bits WITH their sign,
//! in the MLIR executable and in `mindc test`.
//!
//! The check refuses such a store when it knows both types (E2001). It does not know the result
//! of a generic function or of a method, the payload of `unwrap`, or the payload of an enum of
//! another module: these programs run, so their values have to be right.
//!
//! No engine cuts a part of a literal, so the type pass writes the cast: an element, a tuple part,
//! a payload, a field and a constant have the width of their written type.
//!
//! Mutants that turn these tests red: `Typer::store` casts for a 64-bit place only; it is not
//! called for a `let`, for an assignment or for a result (`store_result`); `Typer::part` does
//! nothing; `Typer::fill` leaves out a kind of literal or the last value of a branch;
//! `Typer::set` leaves out an element or a field; `Typer::constant` does nothing.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{assert_both, assert_build, assert_refused, eval_passes};

const DECLS: &str = "struct S { v: u64 }\n\
    fn s_get(s: S) -> u64 { return s.v; }\nfn id<T>(v: T) -> T { return v; }\n\
    fn opt(x: u64) -> Option<u64> { return Some(x); }\n\
    fn res(x: u64) -> Result<u64, i64> { return Ok(x); }\n\
    enum W { A { v: u64 }, B }\nenum X { A { v: i64 }, B }\n";

/// The parameter `x`, a `u64`, as the payload of a variant with named fields: the integer pass
/// knows its type and the check does not, so the program needs no cast. `mindc test` matches no
/// such variant.
const UNKNOWN: &str = "(match W::A { v: x } { W::A { v } => v, W::B => 1, })";

/// A `u64` made of the parameter `x`: the check asks for the cast.
const SOURCES: [&str; 5] = [
    "id(x)",
    "S { v: x }.get()",
    "opt(x).unwrap()",
    "opt(x).unwrap_or(1)",
    "res(x).unwrap()",
];

/// A signed type, a value of it, an operator, the `u64`, and the low bits of the result.
const VALUES: [(&str, i64, &str, i64, i64); 9] = [
    ("i8", 100, "+", 55, -101),
    ("i8", 3, "*", 55, -91),
    ("i8", 100, "|", 155, -1),
    ("i8", 100, "^", 155, -1),
    ("i8", -100, "-", 100, 56),
    ("i16", 32700, "+", 200, -32636),
    ("i16", 300, "*", 200, -5536),
    ("i32", 2147483600, "+", 200, -2147483496),
    ("i32", 65536, "*", 32768, -2147483648),
];

/// The ways of the value `@E` into a place of the type `@T`: the result of the function, the
/// body. A variable goes out as an `i64`, because a 32-bit result is cut at the return.
const PLACES: [(&str, &str, &str); 8] = [
    ("let", "i64", "let b: @T = @E; return b as i64"),
    (
        "assign",
        "i64",
        "let mut b: @T = 1; b = @E; return b as i64",
    ),
    (
        "loop",
        "i64",
        "let mut b: @T = 1; let mut i = 0; while i < 1 { b = @E; i = i + 1; } return b as i64",
    ),
    ("result", "@T", "return @E"),
    ("early", "@T", "if x > 1 { return @E; } return a"),
    ("tail", "@T", "@E"),
    ("branch", "@T", "if x > 1 { @E } else { a }"),
    ("arm", "@T", "match x { 1 => a, _ => @E }"),
];

/// One program for each place: `score` is 1, or 10 and the number of the first wrong row.
#[test]
fn a_signed_place_reads_the_low_bits_with_their_sign() {
    for (place, result, body) in PLACES {
        for cast in [false, true] {
            let (mut functions, mut rows) = (String::new(), String::new());
            for (row, (ty, a, op, x, want)) in VALUES.into_iter().enumerate() {
                let value = match cast {
                    false => format!("a {op} {UNKNOWN}"),
                    true => format!("(a {op} {}) as @T", SOURCES[row % SOURCES.len()]),
                };
                let function = format!(
                    "fn f_{row}(l: i64, x: u64) -> {result} {{ let a: @T = l as @T; {body} }}\n"
                );
                functions.push_str(&function.replace("@E", &value).replace("@T", ty));
                let call = format!("f_{row}({}, {x})", number(a));
                // The sign counts, not the bits only.
                let sign = if want < 0 { "<" } else { ">" };
                rows.push_str(&format!(
                    "    if {call} as i64 != {want} {{ return {code}; }}\n    \
                     if {call} {sign} 0 {{}} else {{ return {code}; }}\n",
                    want = number(want),
                    code = 10 + row
                ));
            }
            let main = format!("{DECLS}{functions}fn score() -> i64 {{\n{rows}    return 1;\n}}");
            assert_on(&format!("sign_{place}"), &main, cast);
        }
    }
}

/// `score` is 1 on both engines, or in the executable alone when the value has no cast.
fn assert_on(stem: &str, main: &str, cast: bool) {
    match cast {
        true => assert_both(stem, main, &[], 1),
        false => assert_build(&format!("{stem}_unknown"), main, &[], 1),
    }
}

/// A part `@T` inside of a value takes `@E`: the declarations, the body that gives the part back.
/// `@S` is the type of `x`, `@N` the number of the row.
const PARTS: [(&str, &str, &str); 19] = [
    (
        "element",
        "",
        "let b: [@T; 2] = [@E, 1]; return b[0] as i64",
    ),
    (
        "store",
        "",
        "let mut b: [@T; 2] = [1, 1]; b[1] = @E; return b[1] as i64",
    ),
    ("list", "", "let b: array<@T> = [@E, 1]; return b[0] as i64"),
    (
        "push",
        "",
        "let mut b: array<@T> = [1]; b = b.push(@E); return b[1] as i64",
    ),
    (
        "list_argument",
        "fn g_@N(b: array<@T>) -> i64 { return b[0] as i64; }",
        "return g_@N([@E])",
    ),
    ("tuple", "", "let b: (@T, i64) = (@E, 1); return b.0 as i64"),
    (
        "tuple_result",
        "fn g_@N(x: @S) -> (@T, i64) { return (@E, 1); }",
        "let (b, c) = g_@N(x); return b as i64",
    ),
    (
        "option",
        "fn g_@N(x: @S) -> Option<@T> { return Some(@E); }",
        "return g_@N(x).unwrap() as i64",
    ),
    (
        "option_tail",
        "fn g_@N(x: @S) -> Option<@T> { if x > 1 { Some(@E) } else { None } }",
        "return g_@N(x).unwrap() as i64",
    ),
    (
        "option_assign",
        "",
        "let mut o: Option<@T> = None; o = Some(@E); return o.unwrap() as i64",
    ),
    (
        "result",
        "fn g_@N(x: @S) -> Result<@T, i64> { return Ok(@E); }",
        "return g_@N(x).unwrap() as i64",
    ),
    (
        "error",
        "fn g_@N(x: @S) -> Result<i64, @T> { return Err(@E); }",
        "match g_@N(x) { Ok(v) => { return 1 }, Err(w) => { return w as i64 } }; return 2",
    ),
    (
        "field",
        "struct G@N { o: Option<@T>, n: i64 }",
        "let g = G@N { o: Some(@E), n: 1 }; return g.o.unwrap() as i64",
    ),
    (
        "field_store",
        "struct G@N { o: Option<@T>, n: i64 }",
        "let mut g = G@N { o: None, n: 1 }; g.o = Some(@E); return g.o.unwrap() as i64",
    ),
    (
        "variant",
        "enum V@N { A(@T), B }",
        "let e = V@N::A(@E); match e { V@N::A(v) => { return v as i64 }, V@N::B => {} }; return 1",
    ),
    (
        "nested",
        "",
        "let o: Option<(@T, i64)> = Some((@E, 1)); let t = o.unwrap(); return t.0 as i64",
    ),
    (
        "parentheses",
        "",
        "let b: (@T, i64) = ((@E, 1)); return b.0 as i64",
    ),
    (
        "block",
        "",
        "let b: (@T, i64) = { (@E, 1) }; return b.0 as i64",
    ),
    (
        "arm",
        "",
        "let b: (@T, i64) = match x { 1 => (1, 1), _ => (@E, 1) }; return b.0 as i64",
    ),
];

/// Each part has the low bits at its written type, for a value whose type the check does not know
/// and for one with the cast.
#[test]
fn a_part_of_a_value_has_its_written_width() {
    let values = [("i8", 155, -101), ("u8", 300, 44), ("i16", 40000, -25536)];
    let signed = UNKNOWN.replace("W::", "X::");
    let unknown = [("u64", UNKNOWN), ("i64", signed.as_str())];
    let written = [("u64", "id(x) as @T"), ("i64", "I { v: x }.get() as @T")];
    for (place, declared, body) in PARTS {
        for (cast, sources) in [(false, unknown), (true, written)] {
            let (mut functions, mut rows) = (String::new(), String::new());
            for (at, (ty, x, want)) in values.into_iter().enumerate() {
                for (by, (from, value)) in sources.into_iter().enumerate() {
                    let row = 2 * at + by;
                    let function = format!("{declared}\nfn f_@N(x: @S) -> i64 {{ {body} }}\n");
                    let function = function.replace("@E", value).replace("@T", ty);
                    functions
                        .push_str(&function.replace("@S", from).replace("@N", &row.to_string()));
                    rows.push_str(&format!(
                        "    if f_{row}({x}) != {want} {{ return {code}; }}\n",
                        want = number(want),
                        code = 10 + row
                    ));
                }
            }
            let main = format!(
                "{DECLS}struct I {{ v: i64 }}\nfn i_get(i: I) -> i64 {{ return i.v; }}\n\
                 {functions}fn score() -> i64 {{\n{rows}    return 1;\n}}"
            );
            assert_on(&format!("part_{place}"), &main, cast);
        }
    }
}

/// `mindc test` reads no map literal: the executable alone.
#[test]
fn a_key_and_a_value_of_a_map_have_their_written_width() {
    let more = UNKNOWN.replace("v: x", "v: x + 300");
    let main = format!(
        "{DECLS}fn f(x: u64) -> i64 {{\n    \
         let m: map<i8, u8> = {{ {UNKNOWN}: {more} }};\n    \
         let k: i8 = 0 - 101;\n    return m.get(k) as i64;\n}}\n\
         fn score() -> i64 {{ if f(155) == 199 {{ return 1; }} return 0; }}"
    );
    assert_build("sign_map", &main, &[], 1);
}

fn number(value: i64) -> String {
    match value {
        ..0 => format!("(0 - {})", value.unsigned_abs()),
        _ => value.to_string(),
    }
}

#[test]
fn a_value_of_another_module_keeps_its_sign() {
    let library = "pub enum E { A(u64), B }\npub struct S { v: u64 }\n\
        pub fn mk(x: u64) -> E { return E::A(x); }\npub fn ms(x: u64) -> S { return S { v: x }; }\n\
        pub fn s_get(s: S) -> u64 { return s.v; }\n\
        pub fn opt(x: u64) -> Option<u64> { return Some(x); }\n";
    let main = "import lib_a;\n\
        fn arm(x: u64) -> i8 { let mut a: i8 = 100; \
        match mk(x) { E::A(v) => { a = (a + v) as i8; }, E::B => {} } return a; }\n\
        fn method(x: u64) -> i8 { let a: i8 = 100; let s = ms(x); return (a + s.get()) as i8; }\n\
        fn payload(x: u64) -> i8 { let a: i8 = 100; let b: i8 = (a + opt(x).unwrap()) as i8; return b; }\n\
        fn score() -> i64 { let want: i8 = 0 - 101;\n    \
        if arm(55) == want && method(55) == want && payload(55) == want { return 1; }\n    \
        return 0; }";
    assert_both("sign_import", main, &[("lib_a", library)], 1);
}

/// `lib_a.K` is the constant of its module, beside a variable with the name `K` too.
#[test]
fn a_name_with_its_module_has_the_type_of_the_module() {
    let library = "pub const K: u8 = 200;\npub const W: i64 = 300;\n\
        pub fn wide(x: i64) -> i64 { return x; }\n";
    let main = |body: &str| {
        format!(
            "import lib_a;\nfn take(v: u8) -> i64 {{ return v as i64; }}\nfn score() -> i64 {{ {body} }}"
        )
    };
    let right = main(
        "let K: i64 = 7; let b: u8 = lib_a.K; \
         if b == 200 && take(lib_a.K) == 200 && K == 7 { return 1; } return 0;",
    );
    assert_both("sign_own_name", &right, &[("lib_a", library)], 1);
    for (name, body) in [
        (
            "name",
            "let W: u8 = 7; let b: u8 = lib_a.W; return take(b) + take(W);",
        ),
        (
            "call",
            "let wide: u8 = 7; let b: u8 = lib_a.wide(9); return take(b) + take(wide);",
        ),
    ] {
        let name = format!("sign_wide_{name}");
        assert_refused(&name, &main(body), &[("lib_a", library)], &["E2001"]);
    }
}

/// `mindc test` reads a constant at its written type, as each other place.
#[test]
fn a_constant_has_its_written_type_in_the_evaluator() {
    let main = "const X: u64 = 155;\nconst Y: i64 = 300;\nconst A: i8 = X;\nconst B: i8 = 100 + X;\n\
        const C: u8 = Y;\nconst D: i64 = B;\nconst E: i8 = 100;\n\
        const U: u8 = 200;\nconst V: i8 = U;\n\
        fn score() -> i64 {\n    \
        if A as i64 == 0 - 101 && B as i64 == 0 - 1 && C as i64 == 44 && D == 0 - 1 && E == 100 \
         && V as i64 == 0 - 56 \
        { return 1; }\n    return 0;\n}";
    let (right, log) = eval_passes("sign_constant", main, &[], 1);
    assert!(right, "{log}");
    let (right, _) = eval_passes("sign_constant", main, &[], 2);
    assert!(!right, "a wrong score must fail");
}

/// The type of the ends, of `s` and of `k`; the first `s`, the operator, `k`, the ends, the result.
type Loop = (
    &'static str,
    &'static str,
    &'static str,
    [i64; 5],
    &'static str,
);
const LOOPS: [Loop; 10] = [
    ("u64", "u64", "u64", [5, 7, 3, 9, 588245], "*"),
    ("u64", "i64", "i64", [5, 7, 3, 1000, 6984], "+"),
    ("u64", "i64", "i64", [5, 7, 3, 30, 6853120830576865139], "*"),
    ("i64", "i8", "i8", [100, 55, 3, 9, -82], "+"),
    ("i64", "i8", "i8", [3, 55, 0, 3, -75], "*"),
    ("i64", "u16", "i8", [65500, -3, 0, 40000, 11036], "+"),
    ("i64", "u16", "i8", [7, -3, 0, 5, 63835], "*"),
    (
        "i64",
        "i32",
        "u8",
        [2147483600, 200, 0, 40, -2147475696],
        "+",
    ),
    (
        "i64",
        "u64",
        "u64",
        [5, 3000000000, 0, 2, 8106511852580896768],
        "*",
    ),
    (
        "i64",
        "u32",
        "u32",
        [4294967200, 4000000007, 0, 11, 1050327021],
        "+",
    ),
];

/// The closed form of a marked loop computes with 64 bits. `s` gets its low bits with its sign, as
/// from the loop.
#[test]
fn a_marked_loop_has_the_value_of_the_loop() {
    let (mut functions, mut rows) = (String::new(), String::new());
    for (at, (ends, ty, term, [first, k, from, to, want], op)) in LOOPS.into_iter().enumerate() {
        for (by, mark) in ["", "#[collapse]"].into_iter().enumerate() {
            let row = 2 * at + by;
            functions.push_str(&format!(
                "fn f_{row}(m: {ends}, n: {ends}, by: i64) -> {ty} {{\n    let k: {term} = by as {term};\n    \
                 let mut s: {ty} = {first};\n    {mark}\n    for i in m..n {{ s = s {op} k; }}\n    return s;\n}}\n"
            ));
            rows.push_str(&format!(
                "    if f_{row}({from}, {to}, {}) as i64 != {} {{ return {}; }}\n",
                number(k),
                number(want),
                10 + row
            ));
        }
    }
    let main = format!("{functions}fn score() -> i64 {{\n{rows}    return 1;\n}}");
    assert_both("sign_marked", &main, &[], 1);
}
