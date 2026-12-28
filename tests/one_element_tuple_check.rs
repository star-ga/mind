// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `(e,)` and `(T,)` are tuples of one element (grammar-syntax.ebnf, types.md): what the check
//! refuses and what it keeps. `§` marks where the refusal stands; it is removed before the check.
#![cfg(feature = "std-surface")]

#[cfg(all(feature = "mlir-build", feature = "cross-module-imports"))]
mod common;
#[path = "one_element_tuple/programs.rs"]
mod programs;

use libmind::{parser, type_checker};
use programs::{LEAVES, PROGRAMS};

/// `(code, line, column)` of each diagnostic of `src`; a parse error is `("E1001", 0, 0)`.
fn found(src: &str) -> Vec<(String, usize, usize)> {
    let Ok(mut module) = parser::parse(src) else {
        return vec![("E1001".to_string(), 0, 0)];
    };
    assert!(libmind::eval::desugar_closures(&mut module, src, None).is_empty());
    assert!(libmind::eval::desugar_traits(&mut module, src, None).is_empty());
    let env = type_checker::TypeEnv::default();
    type_checker::check_module_types(&module, src, &env)
        .iter()
        .map(|d| {
            let at = d.span.as_ref().map_or((0, 0), |s| (s.line, s.column));
            (d.code.to_string(), at.0, at.1)
        })
        .collect()
}

#[rustfmt::skip]
const REFUSED: &[(&str, &str)] = &[
    ("E2005", "fn main() -> i64 {\n    let t = (43,);\n    return t §+ 1;\n}\n"), // x01_add
    ("E2001", "fn main() -> i64 {\n    return §(43,);\n}\n"), // x02_return
    ("E2001", "fn f(t: (i64,)) -> i64 { return 1; }\nfn main() -> i64 {\n    return f(§43);\n}\n"), // x03_int_for_tuple
    ("E2001", "fn f(a: i64) -> i64 { return a; }\nfn main() -> i64 {\n    return f(§(43,));\n}\n"), // x04_tuple_for_int
    ("E2001", "fn main() -> i64 {\n    let x: i64 = §(43,);\n    return x;\n}\n"), // x05_let_i64
    ("E2005", "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    let y = §-t;\n    return 1;\n}\n"), // x06_neg
    ("E2005", "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    if t §< 2 { return 1; }\n    return 2;\n}\n"), // x07_less
    ("E2001", "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    if t §== 43 { return 1; }\n    return 2;\n}\n"), // x08_eq_int
    ("E2001", "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    if t §!= 43 { return 1; }\n    return 2;\n}\n"), // x08_ne_int
    ("E2001", "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    if 43 §== t { return 1; }\n    return 2;\n}\n"), // x08_int_eq
    ("E2001", "fn main() -> i64 {\n    let t: (i64,) = (43,);\n    return §t;\n}\n"), // x09_return_name
    ("E2001", "struct P { n: i64, }\nfn main() -> i64 {\n    let p = P { n: §(43,) };\n    return p.n;\n}\n"), // x10_field_int
    ("E2001", "const C: i64 = §(43,);\nfn main() -> i64 {\n    return C;\n}\n"), // x11_const_int
    ("E2005", "fn main() -> i64 {\n    let t = (43,);\n    return t\n        §+ 1;\n}\n"), // x12_two_lines
    ("E2005", "fn main() -> i64 {\n    let k: i64 = 1;\n    let g = |k; a: i64| -> i64 {\n        let t = (a,);\n        t §+ k\n    };\n    return g(42);\n}\n"), // x13_closure
    ("E2001", "struct S { n: i64, }\ntrait T { fn get(self) -> i64 }\nimpl T for S {\n    fn get(self) -> i64 {\n        return §(self.n,);\n    }\n}\nfn main() -> i64 {\n    let s = S { n: 43 };\n    return s.get();\n}\n"), // x14_method
    ("E2005", "fn main() -> i64 {\n    // (43,) + 1\n    let t = (43,); // one\n    return t §+ 1;\n}\n"), // x15_after_comment
    ("E2005", "fn mk() -> (i64,) { return (43,); }\nfn main() -> i64 {\n    return mk() §+ 1;\n}\n"), // x16_result_of_call
    ("E2001", "fn main() -> i64 {\n    let t: (i64,) = §43;\n    return t.0;\n}\n"), // x21_let_int_to_tuple
    ("E2001", "struct P { t: (i64,), }\nfn main() -> i64 {\n    let p = P { t: §43 };\n    return p.t.0;\n}\n"), // x22_field_int_to_tuple
    ("E2005", "fn main() -> i64 {\n    let t = (6,);\n    return t §& 3;\n}\n"), // e30 bitwise
    ("E2005", "fn main() -> i64 {\n    let t = (6,);\n    let n = §~t;\n    return 1;\n}\n"), // complement
    ("E2001", "fn f() -> i64 { §(43,) }\nfn main() -> i64 { return f(); }\n"), // e37 a tail value
    ("E2001", "fn main() -> i64 {\n    let mut a: [i64; 2] = [1, 3];\n    a[0] = §(40,);\n    return a[0];\n}\n"), // e40 into an element
    ("E2001", "fn main() -> i64 {\n    let a: [i64; 2] = [§(40,), 3];\n    return a[0];\n}\n"), // e43 an element
    ("E2001", "fn main() -> i64 {\n    let o: Option<i64> = Some(§(43,));\n    match o { Some(v) => return v, None => return 1, }\n    return 2;\n}\n"), // e44 a payload
    ("E2001", "fn main() -> i64 {\n    let mut t: (i64,) = (1,);\n    t = §43;\n    return t.0;\n}\n"), // e45 an assignment
    ("E2001", "fn main() -> i64 {\n    let t: ((i64,),) = (§43,);\n    return t.0.0;\n}\n"), // e46 one level less
    ("E2001", "fn main() -> i64 {\n    let t: (i64, i64) = (§(1,), 2);\n    return t.1;\n}\n"), // one level more
    ("E2001", "fn f(t: (i64,)) -> i64 { let (a, b) = §t; return a + b; }\nfn main() -> i64 {\n    return f((1,));\n}\n"), // e27 two names for one
    ("E2001", "fn main() -> i64 {\n    let t: (i64,) = (1,);\n    match t {\n        §(a, b) => return a + b,\n    }\n    return 2;\n}\n"), // e28 a pattern of two for one
    ("E2001", "fn main() -> i64 {\n    let o: Option<(i64,)> = Some((1,));\n    match o {\n        §Some((a, b)) => return a + b,\n        None => return 1,\n    }\n    return 2;\n}\n"), // e29 the same in a payload
    ("E2001", "fn main() -> i64 {\n    let o: Option<(i64,)> = Some((43,));\n    return §o.unwrap();\n}\n"), // an unwrapped one
    ("E2001", "fn main() -> i64 {\n    let c: i64 = 1;\n    let x: i64 = if c == 1 { §(43,) } else { 2 };\n    return x;\n}\n"), // a branch value
    ("E2001", "struct P { n: i64, }\ntrait A { fn add(self, a: i64) -> i64 }\nimpl A for P {\n    fn add(self, a: i64) -> i64 { return self.n + a; }\n}\nfn main() -> i64 {\n    let p = P { n: 1 };\n    return p.add(§(3,));\n}\n"), // a method argument
    ("E2001", "enum E { A(i64), B, }\nfn main() -> i64 {\n    let e = E::A(§(43,));\n    return 1;\n}\n"), // a variant argument
];

#[rustfmt::skip]
const STILL_REFUSED: &[(&str, &str)] = &[
    ("E2001", "fn main() -> i64 {\n    let a: [i64; 3] = [1, 2, 3];\n    return a[(7,)];\n}\n"), // g01_const_oob
    ("E2001", "fn main() -> i64 {\n    let n: i64 = (1.5,);\n    return 3;\n}\n"), // g03_int_float
    ("E2010", "fn main() -> i64 {\n    return (1.5,);\n}\n"), // g05_ret_float
    ("E2005", "fn main() -> i64 {\n    let z: i64 = 1 + (2.5,);\n    return z;\n}\n"), // g08_mixed
    ("E1001", "fn main() -> i64 {\n    assert(1 == 1, 9);\n    return 3;\n}\n"), // g11_assert_three
    ("E2620", "fn main() -> i64 {\n    let (a, b) = (1,);\n    return a;\n}\n"), // g06_binders
    ("E2620", "fn main() -> i64 {\n    let (a,) = (1, 2);\n    return 3;\n}\n"), // g12_one_name_two
    ("E2001", "fn main() -> i64 {\n    let (a,) = 43;\n    return a;\n}\n"), // g13_one_name_int
    ("E2001", "fn main() -> i64 {\n    let b: bool = (5,);\n    return 3;\n}\n"), // g02_bool_int
    ("E2001", "fn main() -> i64 {\n    let y: u8 = (300,);\n    return 3;\n}\n"), // g07_narrow
    ("E2001", "fn main() -> i64 {\n    let s: String = (5,);\n    return 3;\n}\n"), // g09_string
    ("E2001", "fn main() -> i64 {\n    let a: [i64; 3] = [1, 2, 3];\n    let i = (7,);\n    return a[i];\n}\n"), // g10_oob_name
];

#[rustfmt::skip]
const KEPT_FOR_NOW: &[&str] = &[
    "fn main() -> i64 {\n    let x: i64 = 1;\n    assert(x == 1,);\n    return 3;\n}\n", // y01_assert_comma
    "fn main() -> i64 {\n    let x: i64 = 1;\n    if (x == 1,) { return 3; }\n    return 4;\n}\n", // y02_if_comma
    "fn main() -> i64 {\n    let x: i64 = 1;\n    if (x == 1,) && x < 2 { return 3; }\n    return 4;\n}\n", // y03_and_comma
    "fn main() -> i64 {\n    let t = tensor.zeros(f32, (5,));\n    return 43;\n}\n", // r25_shape_one
    "const N: i64 = 5;\nfn main() -> i64 {\n    let t = tensor.zeros(f32, (N,));\n    return 43;\n}\n", // r35_shape_const_one
];

/// A number as a condition is `n != 0` and has the warning of release 0.11. `(5,)` is the number 5
/// there, so it has the warning that `5` has.
#[rustfmt::skip]
const WARNED: &[(&str, usize)] = &[
    ("fn main() -> i64 {\n    if (5,) { return 3; }\n    return 4;\n}\n", 9), // g04_if_int
    ("fn main() -> i64 {\n    if 5 { return 3; }\n    return 4;\n}\n", 8),
    ("fn main() -> i64 {\n    if (1 == 1,) { if 5 { return 3; } }\n    return 4;\n}\n", 23),
];

#[test]
fn a_tuple_of_one_is_not_its_element() {
    for (code, marked) in REFUSED {
        let at = marked.find('§').expect("a mark");
        let src = marked.replacen('§', "", 1);
        let line = marked[..at].matches('\n').count() + 1;
        let column = at - marked[..at].rfind('\n').map_or(0, |i| i + 1) + 1;
        let got = found(&src);
        assert_eq!(
            got.first(),
            Some(&(code.to_string(), line, column)),
            "{src}\n{got:?}"
        );
    }
}

#[test]
fn a_refusal_with_its_code() {
    for (code, src) in STILL_REFUSED {
        let got = found(src);
        assert!(got.iter().any(|d| d.0 == *code), "{src}\n{got:?}");
    }
}

/// The `i64` parameter of these functions of std holds the element of the container.
#[rustfmt::skip]
const ELEMENTS: &[&str] = &[
    "fn main() -> i64 {\n    let mut v: Vec<(i64,)> = vec_new();\n    vec_push(v, (43,));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let v = vec_push(vec_new(), (43, 1));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let mut v: Vec<(i64,)> = vec_new();\n    vec_push(v, (1,));\n    let s = vec_set(v, 0, (43,));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let m: Map<i64, (i64,)> = map_insert(map_new(), 1, (43,));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let mut v: Vec<Option<i64>> = vec_new();\n    vec_push(v, Some(43));\n    return 43;\n}\n",
    "struct P { n: i64, }\nfn main() -> i64 {\n    let mut v: Vec<P> = vec_new();\n    vec_push(v, P { n: 43 });\n    return 43;\n}\n",
];

/// A value that the container does not hold has the answer that it had.
#[rustfmt::skip]
const WRONG_ELEMENTS: &[&str] = &[
    "fn main() -> i64 {\n    let mut v: Vec<i64> = vec_new();\n    vec_push(v, (43,));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let mut v: Vec<i64> = vec_new();\n    vec_push(v, 1);\n    let s = vec_set(v, 0, (43,));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let mut v: Vec<(i64,)> = vec_new();\n    vec_push(v, (43, 1));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    let mut v: Vec<(i64,)> = vec_new();\n    vec_push(v, Some(43));\n    return 43;\n}\n",
    "fn main() -> i64 {\n    vec_push((1,), (43,));\n    return 43;\n}\n",
];

#[test]
fn what_the_container_holds_decides_an_element() {
    for src in ELEMENTS {
        assert_eq!(found(src), Vec::new(), "{src}");
    }
    for src in WRONG_ELEMENTS {
        let codes: Vec<String> = found(src).into_iter().map(|d| d.0).collect();
        assert!(codes.contains(&"E2001".to_string()), "{src} {codes:?}");
    }
}

#[test]
fn right_programs_stay_accepted() {
    let programs = PROGRAMS.iter().map(|row| row.1);
    for src in programs.chain(KEPT_FOR_NOW.iter().copied()) {
        assert_eq!(found(src), Vec::new(), "{src}");
    }
}

#[test]
fn a_number_as_a_condition_has_one_warning() {
    for (src, column) in WARNED {
        let warned = ("value_change".to_string(), 2, *column);
        assert_eq!(found(src), vec![warned], "{src}");
    }
}

/// The rows of `KEPT_FOR_NOW` with a condition and the ones of `WARNED` run too, on both engines. The
/// two others are shapes.
#[cfg(all(feature = "mlir-build", feature = "cross-module-imports"))]
#[test]
fn a_kept_condition_runs() {
    let kept = KEPT_FOR_NOW.iter().filter(|src| !src.contains("tensor."));
    let rows = kept.chain(WARNED.iter().map(|(src, _)| src));
    let mut ran = 0;
    for (at, src) in rows.enumerate() {
        let main = src.replace("fn main() -> i64", "fn score() -> i64");
        common::project_parity::assert_both(&format!("kept_condition_{at}"), &main, &[], 3);
        ran += 1;
    }
    assert_eq!(ran, 6, "the rows with a condition");
}

#[test]
fn a_tuple_of_one_that_leaves_its_region_is_refused() {
    let got = found(LEAVES.1);
    assert!(
        got.iter()
            .any(|d| d.0 == "safety::region_escape" && d.1 == 3),
        "{got:?}"
    );
}
