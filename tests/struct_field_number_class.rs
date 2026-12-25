// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A field of a struct takes a number of its own kind, as a `let` does: an integer in an `f64`
//! field, or a float in an integer field, needs a cast. A read of a float field is a float.

#![cfg(feature = "std-surface")]

use libmind::pipeline::{CompileError, CompileOptions, compile_source_with_name};

const DECLS: &str = "struct Z { v: f64, k: i64 }\nstruct H { v: f32 }\nstruct N { z: Z, q: i64 }\n\
    fn take(z: Z) -> i64 { return z.k; }\nfn whole(k: i64) -> i64 { return k; }\n";

/// The code and the text at the span of the first error, or `accepted`.
fn check(body: &str) -> (String, String) {
    let source = format!("{DECLS}fn f(c: i64, x: f64, p: Z) -> i64 {{ {body} }}\n");
    match compile_source_with_name(&source, None, &CompileOptions::default()) {
        Err(CompileError::TypeError(errors)) => {
            let span = errors[0].span.as_ref().expect("a position");
            let line = source.lines().nth(span.line as usize - 1).unwrap_or("");
            let text = line
                .chars()
                .skip(span.column as usize - 1)
                .take(span.length as usize);
            (errors[0].code.to_string(), text.collect())
        }
        Err(other) => (format!("{other:?}"), String::new()),
        Ok(_) => ("accepted".to_string(), String::new()),
    }
}

#[test]
fn a_field_refuses_a_number_of_the_other_kind_at_the_value() {
    for (body, at) in [
        ("let z: Z = Z { v: c, k: 1 }; return z.k;", "c"),
        ("let z = Z { k: 1, v: c + 1 }; return z.k;", "c + 1"),
        ("let z: Z = Z { v: 1.0, k: 2.5 }; return z.k;", "2.5"),
        ("let z: Z = Z { k: x, v: 1.0 }; return z.k;", "x"),
        (
            "let mut z: Z = Z { v: 1.0, k: 1 }; z.k = 2.5; return z.k;",
            "2.5",
        ),
        (
            "let mut n: N = N { z: p, q: 1 }; n.z.v = c; return n.q;",
            "c",
        ),
    ] {
        assert_eq!(check(body), ("E2015".to_string(), at.to_string()), "{body}");
    }
    // A whole-number literal in an `f64` field is the float, also below zero.
    for body in [
        "let z: Z = Z { v: 3, k: 1 }; return z.k;",
        "let z: Z = Z { v: -3, k: 1 }; return z.k;",
        "let h: H = H { v: 3 }; return c;",
        "let n: N = N { z: Z { v: 3, k: 1 }, q: 1 }; return n.q;",
        "return take(Z { v: 3, k: 1 });",
        "let a: [Z; 1] = [Z { v: 3, k: 1 }]; return c;",
        "let mut z: Z = Z { v: 1.0, k: 1 }; z.v = 3; return z.k;",
    ] {
        assert_eq!(check(body).0, "accepted", "{body}");
    }
}

/// The executable has the float value of such a literal.
#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
mod common;

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
#[test]
fn a_whole_number_literal_in_a_float_field_is_the_float() {
    for (stem, body) in [
        ("field", "let z: Z = Z { v: 3, k: 1 }; let got: f64 = z.v;"),
        (
            "below_zero",
            "let z: Z = Z { v: -3, k: 1 }; let got: f64 = 0.0 - z.v;",
        ),
        ("f32", "let h: H = H { v: 3 }; let got: f64 = h.v as f64;"),
        (
            "nested",
            "let n: N = N { z: Z { v: 3, k: 1 }, q: 1 }; let got: f64 = n.z.v;",
        ),
        (
            "element",
            "let a: [Z; 1] = [Z { v: 3, k: 1 }]; let got: f64 = a[0].v;",
        ),
        (
            "store",
            "let mut z: Z = Z { v: 1.0, k: 1 }; z.v = 3; let got: f64 = z.v;",
        ),
    ] {
        let main = format!(
            "{DECLS}fn score() -> i64 {{ {body} if got / 2.0 == 1.5 {{ return 1; }} return 0; }}\n"
        );
        common::project_parity::assert_build(&format!("float_field_{stem}"), &main, &[], 1);
    }
}

#[test]
fn a_float_field_is_read_as_a_float() {
    for (body, code) in [
        ("return (p.v + 1) as i64;", "E2013"),
        ("if p.v == 3 { return 1; } return 0;", "E2013"),
        (
            "let n: N = N { z: p, q: 1 }; return (n.z.v / 2) as i64;",
            "E2013",
        ),
        ("let w: i64 = p.v; return w;", "E2015"),
        ("return whole(p.v);", "E2027"),
        ("return p.v;", "E2010"),
    ] {
        assert_eq!(check(body).0, code, "{body}");
    }
}

#[test]
fn a_number_of_the_kind_of_the_field_is_taken() {
    for body in [
        "let z: Z = Z { v: 3.0, k: 1 }; return z.k;",
        "let z: Z = Z { v: -3.0, k: -1 }; return z.k;",
        "let z: Z = Z { v: c as f64, k: x as i64 }; return z.k;",
        "let mut z: Z = Z { v: x, k: c }; z.v = z.v + 1.0; z.k = z.k + 1; return z.k;",
        "return (p.v / 2.0) as i64 + p.k;",
        "let w: f64 = p.v; return w as i64;",
        "if p.v > 2.0 { return p.k; } return 0;",
    ] {
        assert_eq!(check(body).0, "accepted", "{body}");
    }
}
