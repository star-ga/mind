// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2036 and E2001: a value fits the written type of the place that it goes to.
//!
//! Mutants that turn these tests red: `fault` in `stored/types.rs` returns `None` (each refusal),
//! `is_handle` returns false (the elements), `Integer::holds` compares the widths only (the sign)
//! or the sign only (the cut), `is_raw` returns false (the list), `Stores::bound` looks at the
//! first binding (the hidden name), `Stores::reported` returns false (the known fault),
//! `check_stored_consts` looks at no constant (the constants), `prelude_payload` or `Stores::map`
//! gives no type (the payloads, the maps), `Stores::closed_loop` is not called or gives `x` no type,
//! `is_zero` returns false or true (the marked loops), `above_i64` returns false and
//! `literal` gives no `Ty::High` (the high numbers), `Stores::foreign` is not called (the
//! C parameters), `Stores::written` reports nothing (the C numbers) or `positions` drops the address.

#![cfg(feature = "std-surface")]

use libmind::{diagnostics::Severity, parser, type_checker};

#[path = "stored_value_fit/foreign.rs"]
mod foreign;

fn codes(source: &str) -> Vec<String> {
    let module = parser::parse(source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
    errors(&module, source)
}

fn errors(module: &libmind::ast::Module, source: &str) -> Vec<String> {
    type_checker::check_module_types(module, source, &Default::default())
        .into_iter()
        .map(|found| found.code.to_string())
        .collect()
}

/// The errors and warnings of `body` in a program with the declarations that the cases use.
fn body(body: &str) -> Vec<String> {
    codes(&format!(
        "struct P {{ x: i64 }}\nstruct N {{ a: i32 }}\nstruct L {{ b: [u8; 2], w: [i64; 2] }}\n\
         enum E {{ A(i64), B }}\nenum C {{ Red, Green }}\nenum Q {{ V(i32), W }}\n\
         type Byte = u8\ntype Half = i32\nconst BIG: i64 = 4294967301\nconst SMALL = 7\nconst UBIG: u64 = 7\nconst AS = 7 as u64\n\
         fn wide() -> i64 {{ return 4294967301 }}\nfn take(n: i32) -> i64 {{ return n as i64 }}\n\
         fn main() -> i64 {{\n    let x: i64 = 4294967301;\n    {body}\n    return 0;\n}}\n"
    ))
}

const LISTS: [(&str, &str); 6] = [
    ("[u8; 4]", "E2036"),
    ("[i16; 4]", "E2036"),
    ("[Byte; 4]", "E2036"),
    ("Vec<u8>", "E2036"),
    ("[i64; 4]", "E2001"),
    ("array<i64>", "E2001"),
];

/// A value that is no integer, with the binding that makes it.
const ALIENS: [&str; 9] = [
    "let v = \"hello\";",
    "let v: String = \"hello\";",
    "let v: Vec<i64> = [1, 2];",
    "let v: [i64; 2] = [1, 2];",
    "let v = P { x: 1 };",
    "let v: Option<i64> = Some(3);",
    "let v = E::A(3);",
    "let v = (1, 2);",
    "let v: f64 = 2.5;",
];

#[test]
fn an_element_takes_no_address_and_no_float() {
    for (list, code) in LISTS {
        for alien in ALIENS {
            let source = format!("{alien} let mut a: {list} = [1, 2, 3, 4]; a[1] = v;");
            // A float can be known to the rule for scalar classes first.
            let got = body(&source);
            let known = alien.contains("f64") && got == ["E2015"];
            assert!(got == [code] || known, "{source}: {got:?}");
        }
    }
}

#[test]
fn every_way_into_an_element_is_checked() {
    for source in [
        "let mut a: [u8; 4] = [1, 2, 3, 4]; a[1] = \"hello\";",
        "let mut a: [u8; 4] = [1, 2, 3, 4]; a[1] = (\"hello\");",
        "let mut a: [u8; 4] = [1, 2, 3, 4]; a[1] = P { x: 1 };",
        "let mut a: [u8; 4] = [1, 2, 3, 4]; a[1] = if x > 1 { \"a\" } else { 2 };",
        "let a: [u8; 2] = [1, \"hello\"];",
        "let a: [[u8; 2]; 2] = [[1, 2], [3, \"hello\"]];",
        "let mut a: [[u8; 2]; 2] = [[1, 2], [3, 4]]; a[1][0] = \"hello\";",
        "let mut l = L { b: [1, 2], w: [1, 2] }; l.b[0] = \"hello\";",
        "let l = L { b: [1, \"hello\"], w: [1, 2] };",
        "let mut a: Vec<u8> = [1, 2]; a = a.push(\"hello\");",
    ] {
        assert_eq!(body(source), ["E2036"], "{source}");
    }
}

#[test]
fn a_32_bit_place_takes_no_64_bit_value() {
    for source in [
        "let t = [4294967301, 1]; let n: i32 = t[0];",
        "let t = (4294967301, 1); let n: i32 = t.0;",
        "let t = (4294967301, 1); let n: Half = t.0;",
        "let p = P { x: 4294967301 }; let n: i32 = p.x;",
        "let p = P { x: 4294967301 }; let mut n: i32 = 0; n = p.x;",
        "let t = [4294967301, 1]; let mut n: u32 = 0; n = t[0];",
        "let xs: Vec<i64> = [4294967301]; let n: i32 = xs.get(0);",
        "let n = take(x);",
        "let t = [4294967301, 1]; let n = take(t[0] + 1);",
        "let n = N { a: x };",
        "let mut n = N { a: 1 }; n.a = x;",
        "let a: [i32; 2] = [x, 1];",
        "let mut a: [i32; 2] = [1, 2]; a[0] = x;",
        "let mut a: Vec<i32> = [1, 2]; a = a.push(x);",
        "let t: (i32, i64) = (x, 1);",
        "let q = Q::V(x);",
        "let o: Option<i32> = Some(x);",
        "let r: Result<i32, i64> = Ok(x);",
        "let r: Result<i64, i32> = Err(x);",
        "let m: map<i64, i32> = { 1: x };",
        "let m: map<i32, i64> = { x: 1 };",
        "let p = P { x: 1 }; let n: i32 = if x > 1 { p.x } else { 1 };",
        "let p = P { x: 1 }; let n: i32 = match x { 1 => p.x, _ => 2 };",
        "for v in [4294967301, 2] { let n: i32 = v; }",
        "let e = E::A(4294967301); match e { E::A(v) => { let n = take(v); }, E::B => {} }",
    ] {
        assert_eq!(body(source), ["E2001"], "{source}");
    }
    for source in [
        "struct P { x: i64 }\nfn g(p: P) -> i32 { return p.x; }\n",
        "struct P { x: i64 }\nfn g(p: P) -> i32 { p.x }\n",
        "fn g(x: i64) -> Option<i32> { if x > 1 { Some(x) } else { None } }\n",
        "struct P { x: i64 }\nfn g(p: P) -> i32 { if p.x > 1 { p.x } else { 1 } }\n",
        "fn g(xs: &[i64]) -> u32 { return xs[0]; }\n",
        "module m { struct P { x: i64 } fn g(p: P) -> i32 { return p.x; } }\n",
    ] {
        assert_eq!(codes(source), ["E2001"], "{source}");
    }
}

/// A type holds a value of another integer type when it holds EACH value of that type. One of
/// the same width with the other sign is taken with a warning (`sign_change`).
#[test]
fn a_sign_or_a_width_is_not_lost() {
    for (from, into, want) in [
        ("u64", "i64", "sign_change"),
        ("i64", "u64", "sign_change"),
        ("i64", "usize", "sign_change"),
        ("i32", "u64", "E2001"),
        ("i32", "u32", "sign_change"),
        ("u32", "i32", "sign_change"),
        ("u8", "i8", "sign_change"),
        ("i16", "u8", "E2001"),
        ("i64", "u16", "E2001"),
        ("i64", "i8", "E2001"),
        ("u32", "i16", "E2001"),
    ] {
        let head = format!("struct S {{ v: {from} }}\nfn f(n: {into}) -> i64 {{ return 1 }}\n");
        for last in [
            "return f(s.v)".to_string(),
            format!("let n: {into} = s.v; return 1"),
            format!("let mut n: {into} = 1; n = s.v; return 1"),
            format!("let n: [{into}; 1] = [s.v]; return 1"),
            format!("let n: Vec<{into}> = [1]; n[0] = s.v; return 1"),
        ] {
            let source = format!("{head}fn g(s: S) -> i64 {{ {last} }}\n");
            assert_eq!(codes(&source), [want], "{source}");
        }
        let source = format!("struct S {{ v: {from} }}\nfn g(s: S) -> {into} {{ return s.v }}\n");
        assert_eq!(codes(&source), [want], "{source}");
        let source = format!("fn g(v: {from}) -> {into} {{ return v as {into} }}\n");
        assert_eq!(codes(&source), Vec::<String>::new(), "{source}");
    }
}

#[test]
fn a_constant_fits_its_written_type() {
    let head = "const W: u64 = 155\nconst X: i64 = 155\nconst N: i32 = 5\nconst F = 7\n\
                const U: u64 = 18446744073709551615\nconst G: i32 = 0 - 1\n";
    for last in [
        "const A: i8 = W",
        "const A: i8 = X",
        "const A: i8 = 100 + W",
        "const A: i32 = X",
        "module m { const A: i8 = X }",
    ] {
        assert_eq!(codes(&format!("{head}{last}\n")), ["E2001"], "{last}");
    }
    for last in [
        "const A: i64 = U",
        "const A: u32 = G",
        "const A: [i64; 2] = [U, 1]",
        "const A: [i64; 2] = [W, 1]",
        // Known: the other sign warns, also where the number fits.
        "const A: i64 = W",
        "const A: u32 = N",
    ] {
        assert_eq!(codes(&format!("{head}{last}\n")), ["sign_change"], "{last}");
    }
    for last in [
        // A constant whose value fits is judged by its value.
        "const A: i8 = W as i8",
        "const A: i64 = N",
        "const A: i8 = F",
        "const A: u64 = W + 1",
        "const A: u64 = 0 - 1",
        "const A: [i32; 2] = [N, F]",
    ] {
        assert_eq!(
            codes(&format!("{head}{last}\n")),
            Vec::<String>::new(),
            "{last}"
        );
    }
}

/// Raw memory is no list, and a list in a number is an address: both warn.
#[test]
fn a_list_takes_no_number() {
    for source in [
        "let v: array<i64> = __mind_vec_zeroed(4);",
        "let mut v: Vec<i64> = (__mind_vec_zeroed(4));",
        "let v: array<u8> = __mind_alloc(64);",
    ] {
        assert_eq!(body(source), ["value_change"], "{source}");
    }
    let handle = "fn hold(x: i64) -> i64 { let xs: array<i64> = [x]; return xs }\n\
                  fn main() -> i64 { let ys: array<i64> = hold(8); return ys.get(0) }\n";
    assert_eq!(codes(handle), ["value_change", "narrowing"]);
    assert_eq!(
        body("let z: i64 = __mind_vec_zeroed(4); let v: array<i64> = [];"),
        Vec::<String>::new()
    );
}

/// One report for one value: a rule that knows the fault already keeps its code.
#[test]
fn a_known_fault_is_reported_once() {
    assert_eq!(body("let n: i32 = x;"), ["E2004"]);
    assert_eq!(body("let n: i32 = wide();"), ["E2004"]);
    assert_eq!(body("let n: i32 = if x > 1 { x } else { 1 };"), ["E2004"]);
}

#[test]
fn what_fits_stays_valid() {
    for source in [
        "let mut a: [u8; 4] = [1, 2, 3, 4]; a[1] = 7; a[2] = x as u8; a[3] = a[1] + 1;",
        "let mut a: [u8; 4] = [1, 2, 3, 4]; a[1] += 3;",
        "let mut a: [i64; 4] = [1, 2, 3, 4]; a[1] = x; a[0] = wide(); a[2] = true as i64;",
        "let mut a: Vec<String> = [\"a\"]; a = a.push(\"b\"); a[0] = \"c\";",
        "let mut a: [P; 2] = [P { x: 1 }, P { x: 2 }]; a[1] = P { x: 3 };",
        "let mut a: [f64; 2] = [1.0, 2.0]; a[1] = 2.5;",
        "let t = [4294967301, 1]; let n: i32 = t[0] as i32; let m: i64 = t[0];",
        "let t: [i32; 2] = [5, 1]; let n: i32 = t[0]; let m = take(t[1]);",
        "let n: i32 = 5; let m: i32 = n + 1; let k: i32 = (m << 2) & 255;",
        "let n: i32 = SMALL; let m = take(SMALL); let k = take(7);",
        "let a: u8 = 1; let b: u32 = a; let c: i64 = b; let d: i16 = a; let e: u64 = b;",
        "let a: i8 = 1; let b: i16 = a; let c: i64 = b; let d: isize = c; let e: i64 = d;",
        "let a: u64 = UBIG; let b: u64 = AS; let c: usize = a; let d: u64 = (a >> 3) + 1;",
        "let a: u64 = 0 - 1; let b: u8 = 5; let c: u8 = b + 1; let d: i64 = b * 2;",
        "let n = N { a: 1 }; let m: i64 = n.a; let k = N { a: n.a };",
        "let o: Option<i32> = Some(5); let u: Option<i64> = Some(x); let v = Some(x);",
        "let r: Result<i64, i32> = Ok(x); let e: Result<i64, i32> = Err(5);",
        "let m: map<i32, i64> = { 1: x };",
        // The inner name hides the wide one.
        "let v = P { x: 1 }; { let v = N { a: 1 }; let n: i32 = v.a; }",
        "let v: i64 = 5; for v in [1 as i32, 2 as i32] { let n = take(v); }",
        "let q = Q::V(1); match q { Q::V(v) => { let n = take(v); }, Q::W => {} }",
    ] {
        assert_eq!(body(source), Vec::<String>::new(), "{source}");
    }
    let inner = "fn v() -> f64 { return 1.5 }\nfn main() -> i64 {\n    fn v() -> i64 { return 1 }\n    \
                 let a: [i64; 1] = [v()];\n    return a[0]\n}\n";
    assert_eq!(codes(inner), Vec::<String>::new());
    let generic = "fn id<T>(v: T) -> T { return v }\nfn main() -> i64 { let n: i32 = 1; let m = id(n); return id(5) }\n";
    assert_eq!(codes(generic), Vec::<String>::new());
}

/// The parameters of a loop over `m..n`, the type of `s`, the step, and whether the step fits.
/// A step that does not fit is refused, or warned when only its sign differs.
const LOOPS: [(&str, &str, &str, &str); 19] = [
    ("m: u64, n: u64", "u64", "s * 7", ""),
    ("m: u64, n: u64", "i64", "s + 7", ""),
    ("m: u64, n: u64", "i64", "s * 7", ""),
    ("m: u64, n: u64", "i64", "s + i", "sign_change"),
    ("m: i64, n: i64, k: i8", "i8", "s + k", ""),
    ("m: i64, n: i64, k: i8", "i8", "k * s", ""),
    ("m: i64, n: i64, k: i8", "i8", "s + (k * 3 - 1)", ""),
    ("m: i64, n: i64, k: i8", "u16", "s + k", ""),
    ("m: i64, n: i64, k: i8", "u16", "s * k", ""),
    ("m: i64, n: i64, k: u8", "i32", "s + (k + 3)", ""),
    ("m: i64, n: i64", "i32", "s + 7", ""),
    ("m: i64, n: i64, k: u64", "u64", "s * k", ""),
    ("m: i64, n: i64, k: i64", "i64", "s + k * i", ""),
    ("m: i64, n: i64, k: i64", "i8", "s + k", "E2001"),
    ("m: i64, n: i64, k: i64", "i8", "s * k", "E2001"),
    ("m: i64, n: i64", "i32", "s + i", "E2001"),
    ("m: i64, n: i64", "i32", "s + (0 - i)", "E2001"),
    ("m: i64, n: i64, k: i8", "i8", "s + k * i", "E2001"),
    ("m: i64, n: i64, k: u32", "i32", "s + k", "E2001"),
];

/// A marked loop is one statement when the types are checked. It stores what the loop without
/// the mark stores, so both get the same answer.
#[test]
fn a_marked_loop_is_judged_as_the_loop() {
    for (params, ty, step, code) in LOOPS {
        let want = if code.is_empty() { vec![] } else { vec![code] };
        for mark in ["", "#[collapse]"] {
            let source = format!(
                "fn f({params}) -> {ty} {{\n    let mut s: {ty} = 5;\n    {mark}\n    \
                 for i in m..n {{ s = {step}; }}\n    return s;\n}}\n"
            );
            let mut module = parser::parse(&source).unwrap_or_else(|e| panic!("{source}: {e:?}"));
            let (told, _) = libmind::opt::collapse::collapse_module(&mut module, &source, None);
            let stays = format!("{module:?}").contains("var: \"i\"");
            // A sum in a type of less than 64 bits has no closed form: the marked loop runs as
            // it is written, with one warning. Each other marked loop is closed.
            let narrow = ty != "i64" && ty != "u64" || params.contains("k: i8");
            let runs = !mark.is_empty() && narrow;
            assert_eq!(stays, mark.is_empty() || runs, "{source}");
            assert_eq!(told.len(), usize::from(runs), "{source}: {told:?}");
            assert!(
                told.iter().all(|one| matches!(one.code, "E2201" | "E2202")
                    && matches!(one.severity, Severity::Warning)),
                "{source}: {told:?}"
            );
            assert_eq!(errors(&module, &source), want, "{source}");
        }
    }
}

/// No `i64` holds a literal above `i64::MAX`: a variable without a written type is a `u64`. A place
/// with a type takes the bits of the literal. An element and a computed number have no type here.
#[test]
fn a_high_number_without_a_type_is_a_u64() {
    for (code, u64_fits, i64_fits) in [
        ("let v = 9223372036854775810; let y: T = v;", true, false),
        (
            "let v = 9223372036854775810; let y: T = v / 2;",
            true,
            false,
        ),
        ("let v = 9223372036854775807; let y: T = v;", false, true),
        (
            "let v = (9223372036854775810, 1); let y: T = v.0;",
            true,
            false,
        ),
        (
            "let (v, w) = (9223372036854775810, 1); let y: T = v;",
            true,
            false,
        ),
        ("let v = (9223372036854775810); let y: T = v;", true, false),
        ("let v = (1, 2); let y: T = v.0;", false, true),
        (
            "let v = [1, 9223372036854775810]; let y: T = v[1];",
            true,
            true,
        ),
        ("let v = 0 - 9223372036854775808; let y: T = v;", true, true),
        ("let v = -9223372036854775808; let y: T = v;", true, true),
    ] {
        for (ty, fits) in [("u64", u64_fits), ("i64", i64_fits)] {
            let want: &[&str] = if fits { &[] } else { &["sign_change"] };
            let code = code.replace('T', ty);
            assert_eq!(body(&code), want, "{code}");
        }
    }
    // `^` gives the same 64 bits for both readings: an `i64` takes them and says so.
    let xor = "let v: T = 1; let y: T = v ^ 9223372036854775810;";
    assert!(body(&xor.replace('T', "u64")).is_empty());
    assert_eq!(body(&xor.replace('T', "i64")), ["narrowing"]);
}

/// A written `i64` cuts a literal above its largest value and warns; a written `u64` takes it.
#[test]
fn a_high_number_warns_where_the_written_type_is_signed() {
    for code in [
        "let y: T = 9223372036854775810;",
        "let v: (T, i64) = (9223372036854775810, 1); let y: T = v.0;",
    ] {
        assert!(body(&code.replace('T', "u64")).is_empty(), "{code}");
        assert_eq!(body(&code.replace('T', "i64")), ["narrowing"], "{code}");
    }
}

/// The variable of a loop over such numbers is a `u64` too.
#[test]
fn a_loop_over_high_numbers_counts_in_u64() {
    let high = "9223372036854775810..9223372036854775813";
    let edge = "9223372036854775806..9223372036854775808";
    for (range, ty, fits) in [
        (high, "u64", true),
        (high, "i64", false),
        (edge, "u64", true),
        (edge, "i64", false),
        ("9223372036854775805..9223372036854775807", "i64", true),
        ("(0 - 2)..2", "i64", true),
        ("-2..2", "i64", true),
    ] {
        let found = body(&format!("for i in {range} {{ let y: {ty} = i; }}"));
        let want: &[&str] = if fits { &[] } else { &["sign_change"] };
        assert_eq!(found, want, "{range} {ty}");
    }
}
