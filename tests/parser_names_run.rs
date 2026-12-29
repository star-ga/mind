// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Names that made another program than the written one:
//!
//! * a `const` inside a function was no name: a read found the `const` of the file;
//! * a function or a type inside a function shared one name with another one of the file;
//!   an inner function now has a name of its own, and so do its calls;
//! * a struct with the name of an integer type of 8 or 16 bits crashed the program;
//! * a function `assert` or `return` of the program was not called;
//! * a `pub` or a new value of a `&mut` parameter inside a function is taken as it was.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test parser_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::legs;

use libmind::parser::parse_with_diagnostics;

const T: &str = "parser_names_run";

/// Is the text refused with a message that holds `part`?
fn refused(src: &str, part: &str) {
    let found = parse_with_diagnostics(src).expect_err(src);
    assert!(
        found.iter().any(|d| d.message.contains(part)),
        "{src}: {found:?}"
    );
}

/// The exit status of the executable is `want`, and `mindc check` accepts the text.
fn gives(stem: &str, src: &str, want: i32) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 0, "{stem}: {said}");
    if let Some(got) = legs::mlir_exit(T, stem, src) {
        assert_eq!(got, want, "{stem}");
    }
}

const OWN_CONSTS: &str = "const N: i64 = 5
fn f1() -> i64 {
    const N: i64 = 3
    N
}
fn f2() -> i64 {
    const N: i64 = 4
    N
}
fn f3() -> i64 { N }
fn f4(z: i64) -> i64 {
    let mut s: i64 = 0
    if z > 0 {
        const N: i64 = 1
        s = N
    }
    s + N
}
";

#[test]
fn a_const_of_a_function_belongs_to_it() {
    let src =
        format!("{OWN_CONSTS}pub fn main() -> i64 {{ return f1() * 100 + f2() * 10 + f3(); }}\n");
    gives("own_consts", &src, (345 % 256) as i32);
    let tests = "#[test]\nfn t() { assert f1() * 100 + f2() * 10 + f3() == 345; }\n\
                 #[test]\nfn u() { assert f4(1) == 6; }\n";
    let (code, said) = legs::eval_test(T, "own_consts_test", &format!("{OWN_CONSTS}{tests}"));
    assert_eq!(code, 0, "{said}");
    let src = "fn f() -> i64 {\n    const K: i64 = 6\n    const L: i64 = K + 1\n    L\n}\n\
               pub fn main() -> i64 { return f(); }\n";
    gives("own_const_alone", src, 7);
}

#[test]
fn a_const_of_a_function_keeps_its_value() {
    for store in ["K = 2", "K += 1"] {
        let src = format!(
            "fn f() -> i64 {{\n    const K: i64 = 1\n    {store}\n    K\n}}\n\
             pub fn main() -> i64 {{ return f(); }}\n"
        );
        refused(&src, "keeps its value");
    }
    let src = "const K: i64 = 9\nfn f() -> i64 {\n    const K: i64 = 1\n    \
               let g = |; x: i64| { x + K }\n    g(1)\n}\npub fn main() -> i64 { return f(); }\n";
    refused(src, "of the function around");
    let src = "fn f() -> i64 {\n    let mut k: i64 = 1\n    k = 2\n    k\n}\n\
               pub fn main() -> i64 { return f(); }\n";
    gives("let_mut_changes", src, 2);
}

/// The evaluator has a scope for each inner type; a build has one table of types for the file.
#[test]
fn two_types_of_one_name_inside_functions() {
    let structs = "fn f1() -> i64 {\n    struct S { a: i64, b: i64 }\n    let s: S = S { a: 1, b: 2 }\n    s.a\n}\n\
                   fn f2() -> i64 {\n    struct S { b: i64, a: i64 }\n    let s: S = S { a: 4, b: 3 }\n    s.a\n}\n";
    let enums = "fn f1() -> i64 {\n    enum E { X, Y }\n    match E::Y { E::X => 0, E::Y => 1 }\n}\n\
                 fn f2() -> i64 {\n    enum E { Y, X }\n    match E::Y { E::X => 5, E::Y => 4 }\n}\n";
    for (items, kind) in [(structs, "`struct S`"), (enums, "`enum E`")] {
        let main = "pub fn main() -> i64 { return f1() * 10 + f2(); }\n";
        let (code, said) = legs::check(T, "inner_types_check", &format!("{items}{main}"));
        assert_ne!(code, 0, "{said}");
        let part = format!("{kind} is declared inside a function");
        assert!(said.contains("E2330") && said.contains(&part), "{said}");
        for (claim, right) in [(14, true), (13, false)] {
            let test =
                format!("{items}#[test]\nfn t() {{ assert f1() * 10 + f2() == {claim}; }}\n");
            let (code, said) = legs::eval_test(T, "inner_types", &test);
            assert_eq!(code == 0, right, "{claim}: {said}");
            assert!(said.contains("1 test"), "{claim}: {said}");
        }
    }
    let src = "struct P { x: i64, y: i64 }\nenum T { A, B }\nfn f() -> i64 {\n    \
               struct P { x: i64, y: i64 }\n    enum T { A, B }\n    let p = P { x: 3, y: 4 }\n    \
               match T::B { T::A => 1, T::B => p.x * 10 + p.y }\n}\npub fn main() -> i64 { return f(); }\n";
    gives("same_inner_types", src, 34);
    // The build has no read of a field of a struct that only a function declares (E6009).
    let items = "fn f1() -> i64 {\n    struct A { a: i64 }\n    let s: A = A { a: 1 }\n    s.a\n}\n\
                 fn f2() -> i64 {\n    struct B { b: i64 }\n    let s: B = B { b: 4 }\n    s.b\n}\n";
    let main = "pub fn main() -> i64 { return f1() * 10 + f2(); }\n";
    let (code, said) = legs::check(T, "own_type_names", &format!("{items}{main}"));
    assert_eq!(code, 0, "{said}");
    for (claim, right) in [(14, true), (13, false)] {
        let test = format!("{items}#[test]\nfn t() {{ assert f1() * 10 + f2() == {claim}; }}\n");
        let (code, said) = legs::eval_test(T, "own_type_names_test", &test);
        assert_eq!(code == 0, right, "{claim}: {said}");
        assert!(said.contains("1 test"), "{claim}: {said}");
    }
}

#[test]
fn a_function_inside_a_function_has_a_name_of_its_own() {
    let src = "fn h() -> i64 { 9 }\nfn a() -> i64 { fn h() -> i64 { 1 } h() }\n\
               pub fn main() -> i64 { return a() * 10 + h(); }\n";
    gives("inner_name_twice", src, 19);
    let src = "fn a() -> i64 { fn h() -> i64 { 2 } h() }\n\
               fn b() -> i64 { let k = 1; fn h() -> i64 { 3 } if k > 0 { return h(); } 0 }\n\
               pub fn main() -> i64 { return a() * 10 + b(); }\n";
    gives("two_inner_functions", src, 23);
    let src = "fn h() -> i64 { 9 }\nfn a() -> i64 { fn k() -> i64 { 1 } k() }\n\
               pub fn main() -> i64 { return a() * 10 + h(); }\n";
    gives("own_fn_name", src, 19);
}

#[test]
fn the_name_of_a_narrow_integer_type_names_no_struct() {
    for name in ["u8", "i8", "u16", "i16"] {
        let src = format!(
            "struct {name} {{ a: i64 }}\npub fn main() -> i64 {{ let s = {name} {{ a: 5 }}; return s.a; }}\n"
        );
        refused(&src, "name of a built-in type");
        let src = format!("enum {name} {{ A, B }}\npub fn main() -> i64 {{ return 0; }}\n");
        refused(&src, "name of a built-in type");
    }
    for name in [
        "U8", "u64", "i64", "i32", "u32", "f32", "f64", "bool", "diff", "tensor", "Tensor",
    ] {
        let src = format!(
            "struct {name} {{ a: i64 }}\npub fn main() -> i64 {{ let s = {name} {{ a: 5 }}; return s.a; }}\n"
        );
        gives(&format!("own_struct_{name}"), &src, 5);
    }
}

/// The declaration alone is right: `statement_words_run` holds the refusal of the statement.
#[test]
fn a_function_with_the_name_of_a_statement_word() {
    for name in ["assert", "return", "break", "continue"] {
        let src = format!(
            "fn {name}(x: i64) -> i64 {{ x + 90 }}\npub fn main() -> i64 {{ return 0; }}\n"
        );
        assert!(parse_with_diagnostics(&src).is_ok(), "{src}");
    }
    let src = "struct S { a: i64 }\ntrait T { fn assert(self) -> i64; }\nimpl T for S {\n    \
               fn assert(self) -> i64 { self.a }\n}\n\
               pub fn main() -> i64 { let s = S { a: 7 }; return s.assert(); }\n";
    assert!(
        parse_with_diagnostics(src).is_ok(),
        "a method is called behind a `.`"
    );
}

/// The check refuses the text with `E2402`.
fn loses(stem: &str, src: &str) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 1, "{stem}: {said}");
    assert!(said.contains("E2402"), "{stem}: {said}");
}

/// The check takes the text with the warning `value_change`.
fn keeps(stem: &str, src: &str) {
    let (code, said) = legs::check(T, stem, src);
    assert_eq!(code, 0, "{stem}: {said}");
    let warned = said.contains("value_change") && said.contains("keeps the old one");
    assert!(warned, "{stem}: {said}");
}

/// A new value for a `&mut` parameter is a value of the function: the program reads it there. The
/// variable of the caller keeps its own, so a caller that reads it afterwards is refused, and is
/// warned when the function gives the new value back.
#[test]
fn a_new_value_for_a_mut_parameter_stays_in_the_function() {
    for (stem, src, want) in [
        (
            "bump",
            "fn bump(n: &mut i64) -> i64 { n = n + 1; return n; }\n\
             pub fn main() -> i64 { let mut k: i64 = 5; return bump(&mut k); }\n",
            6,
        ),
        (
            "advance",
            "fn adv(pos: &mut i64, step: i64) -> i64 { let at: i64 = pos; pos += step; \
             return at + pos; }\n\
             pub fn main() -> i64 { let mut k: i64 = 2; return adv(&mut k, 3); }\n",
            7,
        ),
        (
            "new_list",
            "fn two(xs: &mut array<i64>) -> i64 { xs = [5, 7]; return xs[0] + xs[1]; }\n\
             pub fn main() -> i64 { let mut v: array<i64> = [1]; return two(&mut v); }\n",
            12,
        ),
        (
            "new_record",
            "struct Counter { n: i64 }\n\
             fn fresh(c: &mut Counter) -> i64 { c = Counter { n: 9 }; return c.n; }\n\
             pub fn main() -> i64 { let mut c = Counter { n: 1 }; return fresh(&mut c); }\n",
            9,
        ),
        (
            "new_flag",
            "fn flag(on: &mut bool) -> i64 { on = true; if on { return 4; } return 0; }\n\
             pub fn main() -> i64 { let mut b: bool = false; return flag(&mut b); }\n",
            4,
        ),
    ] {
        gives(stem, src, want);
    }
    for (i, store) in ["p = p + 1", "p += 1", "p = 4"].into_iter().enumerate() {
        let src = format!(
            "fn inc(p: &mut i64) -> i64 {{ {store}; p }}\n\
             pub fn main() -> i64 {{ let mut x: i64 = 5; inc(&mut x); return x; }}\n"
        );
        keeps(&format!("caller_keeps_{i}"), &src);
        let taken = src.replace("inc(&mut x); return", "x = inc(&mut x); return");
        gives(
            &format!("caller_takes_{i}"),
            &taken,
            if i == 2 { 4 } else { 6 },
        );
    }
    let src = "struct S { a: i64 }\nfn set(p: &mut S) { p = S { a: 2 } }\n\
               pub fn main() -> i64 { let mut s = S { a: 1 }; set(&mut s); return s.a; }\n";
    loses("caller_keeps_record", src);
    let src = "struct S { a: i64 }\nfn set(p: &mut S) { p.a = 6 }\n\
               fn own(p: i64) -> i64 { p = p + 1; p }\n\
               pub fn main() -> i64 { let mut s = S { a: 1 }; set(&mut s); return s.a + own(1); }\n";
    gives("field_of_mut", src, 8);
}
