// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Forms that have no right value were accepted without a word: a record literal that leaves a
//! field out (every field behind it moved), a String times an integer (the address was
//! multiplied), `for` over a String (no iteration), `print` of an enum with a value and an enum
//! returned as a number (both wrote an address). Each is refused with its place; beside each
//! stands the written form that stays accepted.
//!
//! Gate: `cargo test --features "std-surface cross-module-imports"
//!                   --test refuse_valueless_forms`

#![cfg(feature = "std-surface")]

use libmind::pipeline::{CompileError, CompileOptions, compile_source_with_name};

/// The codes and messages that `mindc check` and `mindc build` give before lowering.
fn refused(src: &str) -> Vec<(&'static str, String)> {
    match compile_source_with_name(src, None, &CompileOptions::default()) {
        Ok(_) => Vec::new(),
        Err(CompileError::TypeError(found)) => {
            found.into_iter().map(|d| (d.code, d.message)).collect()
        }
        Err(other) => panic!("not a type error: {other:?}\n{src}"),
    }
}

/// The codes that stop a runnable artifact of a program that the check accepts.
fn blocked(src: &str) -> Vec<&'static str> {
    let products = compile_source_with_name(src, None, &CompileOptions::default())
        .unwrap_or_else(|e| panic!("the check accepts this program, got {e:?}\n{src}"));
    products.runnable_blockers.iter().map(|d| d.code).collect()
}

fn check_refuses(code: &str, word: &str, sources: &[&str]) {
    for src in sources {
        let found = refused(src);
        assert!(
            found.iter().any(|(c, m)| *c == code && m.contains(word)),
            "expected {code} naming {word:?}, got {found:?}\n{src}"
        );
    }
}

fn stays(sources: &[&str]) {
    for src in sources {
        assert_eq!(blocked(src), Vec::<&str>::new(), "{src}");
    }
}

#[test]
fn a_record_literal_names_every_field() {
    check_refuses(
        "E2001",
        "`a`",
        &[
            "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { b: 7 }; return p.a }\n",
            "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { b: 5 }; return p.b }\n",
            "struct P { a: i64, b: i64 }\nfn f(p: P) -> i64 { p.b }\nfn main() -> i64 { f(P { b: 1 }) }\n",
            "module m { pub struct P { a: i64, b: i64 } }\nfn main() -> i64 { let p = P { b: 3 }; p.b }\n",
        ],
    );
    // The last field too: a read of it gave 0, and a write of it went past the record.
    check_refuses(
        "E2001",
        "`b`",
        &[
            "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { a: 3 }; return p.b }\n",
            "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { a: 3 }; return p.a + 10 }\n",
            "struct N { a: u8, b: i32 }\nfn main() -> i64 { let p = N { a: 6 }; return p.a as i64 }\n",
            "module m { pub struct P { a: i64, b: i64 } }\nfn main() -> i64 { let p = P { a: 3 }; p.a }\n",
        ],
    );
    // A narrow field stands closer than the 8 bytes that the literal stored it in.
    check_refuses(
        "E2001",
        "`c`",
        &[
            "struct N { a: u8, b: i32, c: i64 }\nfn main() -> i64 { let p = N { a: 6, b: 7 }; p.b as i64 }\n",
            "struct N { a: u8, b: i32, c: i64 }\nfn main() -> i64 { let p = N { b: 7, a: 6 }; p.c }\n",
        ],
    );
}

#[test]
fn a_record_literal_names_no_other_field_and_none_twice() {
    check_refuses(
        "E2001",
        "has no field `c`",
        &[
            "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { a: 1, b: 2, c: 3 }; p.a }\n",
        ],
    );
    check_refuses(
        "E2001",
        "names the field `a` twice",
        &[
            "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { a: 1, b: 2, a: 3 }; p.a }\n",
            "struct P { a: i64, b: i64 }\nfn say() -> i64 { print(9); 9 }\n\
             fn main() -> i64 { let p = P { a: 1, a: say(), b: 2 }; p.b }\n",
        ],
    );
}

#[test]
fn a_record_literal_with_every_field_stays() {
    stays(&[
        "struct P { a: i64, b: i64 }\nfn main() -> i64 { let p = P { b: 7, a: 1 }; p.a + p.b }\n",
        "struct E {}\nfn main() -> i64 { let e = E {}; 3 }\n",
        "struct Rect { a: i64, b: i64 }\nenum Shape { Rect { w: i64 }, Dot }\n\
         fn main() -> i64 { let s = Shape.Rect { w: 6 }; match s { Shape.Rect { w } => w, _ => 0 } }\n",
    ]);
}

#[test]
fn a_string_takes_no_multiplication() {
    check_refuses(
        "E2005",
        "string_push_str",
        &[
            "use std.string;\nfn main() -> i64 { let t: String = \"ab\" * 3; string_len(t) }\n",
            "use std.string;\nfn f(s: String) -> i64 { string_len(s * 2) }\n",
            "use std.string;\nfn main() -> i64 { let s = \"ab\"; let t = 2 * s; 1 }\n",
        ],
    );
    stays(&[
        "use std.string;\nfn main() -> i64 { let s = \"ab\"; string_len(s) * 3 }\n",
        "fn main() -> i64 { let a = 6; a * 7 }\n",
    ]);
}

#[test]
fn for_walks_the_bytes_of_a_string() {
    stays(&[
        "fn main() -> i64 { let s = \"ab\"; let mut n = 0; for x in s { n = n + 1; } n }\n",
        "fn f(s: String) -> i64 { let mut n = 0; for x in s { n = n + 1; } n }\n",
        "fn main() -> i64 { let mut n = 0; for x in \"ab\" { n = n + 1; } n }\n",
        "use std.string;\nfn main() -> i64 { let s = \"ab\"; let mut n = 0; \
         for i in 0..string_len(s) { n = n + string_get_byte(s, i); } n }\n",
        "fn main() -> i64 { let w = [\"a\", \"b\"]; let mut n = 0; for x in w { n = n + 1; } n }\n",
    ]);
}

#[test]
fn print_of_an_enum_with_a_value_is_no_artifact() {
    let shape = "enum Shape { Circle(i64), Empty }\n";
    for body in [
        "fn main() -> i64 { let s: Shape = Shape::Circle(3); print(s); 7 }\n",
        "fn main() -> i64 { let s = Shape::Empty; print(s); 7 }\n",
        "fn main() -> i64 { print(Shape::Circle(3)); 7 }\n",
        "fn f(s: Shape) -> i64 { print(s); 7 }\n",
        "fn g() -> Shape { Shape::Empty }\nfn main() -> i64 { print(g()); 7 }\n",
    ] {
        let found = blocked(&format!("{shape}{body}"));
        assert!(found.contains(&"lower.print_operand"), "{found:?} {body}");
    }
    stays(&[
        "enum Color { Red, Green }\nfn main() -> i64 { let c = Color::Green; print(c); 7 }\n",
        "enum Shape { Circle(i64), Empty }\nfn main() -> i64 { let s = Shape::Circle(3); \
         match s { Shape::Circle(r) => { print(r); } Shape::Empty => { print(0); } } 7 }\n",
    ]);
}

#[test]
fn an_enum_value_is_no_number_result() {
    let res = "enum Res { Good(i64), Empty }\n";
    for body in [
        "fn code() -> i64 { let r = Res::Good(7); return r; }\n",
        "fn code() -> i64 { let r = Res::Good(7); r }\n",
        "fn code() -> i64 { let a = Res::Empty; let r = a; r }\n",
        "fn code(c: i64) -> i64 { let r = Res::Good(c); if c > 0 { r } else { 0 } }\n",
        "fn code(c: i64) -> i64 { if c > 0 { let r = Res::Good(c); return r; } 0 }\n",
        "fn make() -> Res { Res::Good(7) }\nfn code() -> i64 { let r = make(); return r; }\n",
        "fn code() -> i64 { let r: Res = Res::Good(7); r }\n",
        "fn code(r: Res) -> i64 { return r; }\n",
    ] {
        // The check refuses it where it knows the value; else the build stops.
        let src = format!("{res}{body}");
        match refused(&src).as_slice() {
            [] => {
                let found = blocked(&src);
                assert!(
                    found.contains(&"lower::enum_handle_in_scalar_return"),
                    "{found:?} {body}"
                );
            }
            found => assert!(found.iter().any(|(c, _)| *c == "E2001"), "{found:?} {body}"),
        }
    }
}

#[test]
fn a_number_taken_out_of_an_enum_stays_a_result() {
    let res = "enum Res { Good(i64), Empty }\n";
    for body in [
        "fn code() -> i64 { let r = Res::Good(7); match r { Res::Good(v) => v, Res::Empty => 0 } }\n",
        "fn code() -> i64 { let r = Res::Good(7); let r = 3; return r; }\n",
        "fn code() -> i64 { let r = 3; if r > 0 { let r = Res::Good(1); } r }\n",
        "fn code() -> Res { let r = Res::Good(7); return r; }\n",
        "fn take(r: Res) -> i64 { 1 }\nfn code() -> i64 { let r = Res::Good(7); take(r) }\n",
    ] {
        stays(&[&format!("{res}{body}")]);
    }
    stays(&[
        "enum Mode { On, Off }\nfn code() -> i64 { let m = Mode::Off; return m as i64; }\n",
        "enum Mode { On, Off }\nfn code(m: Mode) -> i64 { match m { Mode::On => 1, Mode::Off => 0 } }\n",
    ]);
}
