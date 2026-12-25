// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A field of a record keeps its type where it is loaded: every comparison, `/`, `%` and `>>` of a
//! field of each scalar type, at the ends of its range, in every place a record stands, in a build
//! and in `mindc test`. The values come from the model below. A record with an `f32` field does
//! not build yet, and `mindc test` does not run a record that is kept in a `Vec`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

#[derive(Clone, Copy)]
enum Value {
    Int(i128),
    Float(f64),
    Bool(bool),
}

/// A place of a record: the parameters and the set-up of the function that holds the operation,
/// its arguments, the set-up of the caller and the two fields. `va` and `vb` give the two values.
struct Place {
    name: &'static str,
    params: &'static str,
    setup: &'static str,
    args: &'static str,
    caller: &'static str,
    a: &'static str,
    b: &'static str,
}

#[rustfmt::skip]
const PLACES: &[Place] = &[
    Place { name: "local", params: "", args: "", caller: "",
        setup: "let p: P = P { x: va(), y: vb() };", a: "p.x", b: "p.y" },
    Place { name: "param", params: "p: P, q: P", setup: "", args: "p, q",
        caller: "let p: P = P { x: va(), y: va() };\n    let q: P = P { x: vb(), y: vb() };",
        a: "p.x", b: "q.x" },
    Place { name: "result", params: "", setup: "", args: "", caller: "", a: "mk().x", b: "mk().y" },
    Place { name: "nested", params: "w: W", setup: "", args: "w",
        caller: "let w: W = W { s: P { x: va(), y: vb() }, k: 0 };", a: "w.s.x", b: "w.s.y" },
    Place { name: "array_literal", params: "", args: "", caller: "",
        setup: "let k: [P; 2] = [P { x: va(), y: va() }, P { x: vb(), y: vb() }];",
        a: "k[0].x", b: "k[1].x" },
    Place { name: "array_stored", params: "", args: "", caller: "",
        setup: "let mut k: array<P> = [P { x: va(), y: va() }, P { x: va(), y: va() }];\n    k[1] = P { x: vb(), y: vb() };",
        a: "k[0].x", b: "k[1].x" },
    Place { name: "vec", params: "", args: "", caller: "",
        setup: "let v = vec_push(vec_push(vec_new(), P { x: va(), y: va() }), P { x: vb(), y: vb() });\n    let p: P = vec_get(v, 0);\n    let q: P = vec_get(v, 1);",
        a: "p.x", b: "q.x" },
    Place { name: "payload", params: "h: H, z: P", args: "h, z",
        setup: "let p: P = match h { H.F(r) => r, H.G => z };",
        caller: "let h: H = H.F(P { x: va(), y: vb() });\n    let z: P = P { x: vb(), y: vb() };",
        a: "p.x", b: "p.y" },
    Place { name: "pattern", params: "p: P", setup: "", args: "p",
        caller: "let p: P = P { x: va(), y: vb() };",
        a: "match p { P { x: c, y: d } => c }", b: "match p { P { x: c, y: d } => d }" },
    Place { name: "let_untyped", params: "p: P", setup: "let a = p.x;\n    let c = p.y;",
        args: "p", caller: "let p: P = P { x: va(), y: vb() };", a: "a", b: "c" },
    Place { name: "let_typed", params: "p: P", setup: "let a: T = p.x;\n    let c: T = p.y;",
        args: "p", caller: "let p: P = P { x: va(), y: vb() };", a: "a", b: "c" },
];

/// The pairs of values of `ty`: both ends of its range, and negative numbers.
fn pairs(ty: &str) -> Vec<(Value, Value)> {
    use Value::{Bool, Float, Int};
    if ty == "bool" {
        return vec![(Bool(true), Bool(false)), (Bool(false), Bool(true))];
    }
    if ty.starts_with('f') {
        return vec![(Float(-2.0), Float(-1.0)), (Float(-3.5), Float(2.5))];
    }
    let bits: u32 = ty[1..].parse().unwrap_or(64);
    let pairs = if ty.starts_with('i') {
        let low = -(1i128 << (bits - 1));
        vec![(low, 7), (-low - 1, low), (-7, 2)]
    } else {
        let (top, half) = ((1i128 << bits) - 1, 1i128 << (bits - 1));
        vec![(top, 7), (0, top), (half, half - 1)]
    };
    pairs.into_iter().map(|(a, b)| (Int(a), Int(b))).collect()
}

/// The source text of `value` as a `ty`.
fn text(ty: &str, value: Value) -> String {
    match value {
        Value::Bool(value) => value.to_string(),
        Value::Float(value) if ty == "f32" => format!("{value:?} as f32"),
        Value::Float(value) => format!("{value:?}"),
        Value::Int(v) if v == i128::from(i64::MIN) => format!("0 - {} - 1", i64::MAX),
        Value::Int(v) if v < 0 => format!("(0 - {}) as {ty}", -v),
        // A number above `i64::MAX` as the word that it has.
        Value::Int(v) if v > i128::from(i64::MAX) => format!("(0 - {}) as {ty}", (1i128 << 64) - v),
        Value::Int(v) => format!("{v} as {ty}"),
    }
}

/// The operations on `a` and `b`, each with the number that it prints.
fn operations(ty: &str, a: &str, b: &str, values: (Value, Value)) -> Vec<(String, i64)> {
    let bit = |name: &str, holds: bool| (format!("b({a} {name} {b})"), i64::from(holds));
    match values {
        (Value::Bool(x), Value::Bool(y)) => vec![bit("==", x == y), bit("!=", x != y)],
        (Value::Float(x), Value::Float(y)) => vec![
            bit("==", x == y),
            bit("!=", x != y),
            bit("<", x < y),
            bit("<=", x <= y),
            bit(">", x > y),
            bit(">=", x >= y),
            (
                format!("b({a} / {b} < 1.0 as {ty})"),
                i64::from(x / y < 1.0),
            ),
        ],
        (Value::Int(x), Value::Int(y)) => vec![
            bit("==", x == y),
            bit("!=", x != y),
            bit("<", x < y),
            bit("<=", x <= y),
            bit(">", x > y),
            bit(">=", x >= y),
            (format!("({a} / {b}) as i64"), (x / y) as i64),
            (format!("({a} % {b}) as i64"), (x % y) as i64),
            (format!("({a} >> 1) as i64"), (x >> 1) as i64),
        ],
        _ => unreachable!("a pair has one kind"),
    }
}

/// One program for `ty`: a function for each operation in each place, a `main` that prints every
/// value and a test for each place that asserts it.
fn program(ty: &str) -> (String, Vec<String>) {
    let mut source = String::from(
        "import std.vec;\n\nstruct P { x: T, y: T }\nstruct W { s: P, k: i64 }\nenum H { F(P), G }\n\nfn b(x: bool) -> i64 { if x { 1 } else { 0 } }\n",
    );
    let (mut main, mut tests, mut want) = (String::new(), String::new(), Vec::new());
    for (p, values) in pairs(ty).into_iter().enumerate() {
        let (va, vb) = (text(ty, values.0), text(ty, values.1));
        source += &format!("fn va{p}() -> T {{ {va} }}\nfn vb{p}() -> T {{ {vb} }}\n");
        source += &format!("fn mk{p}() -> P {{ P {{ x: va{p}(), y: vb{p}() }} }}\n");
        for place in PLACES {
            let own = |text: &str| {
                let text = text.replace("va()", &format!("va{p}()"));
                text.replace("vb()", &format!("vb{p}()"))
                    .replace("mk()", &format!("mk{p}()"))
            };
            let caller = own(place.caller);
            let mut test = format!("#[test]\nfn {}_{p}() {{\n    {caller}\n", place.name);
            for (k, (of, value)) in operations(ty, place.a, place.b, values).iter().enumerate() {
                let name = format!("{}_{p}_{k}", place.name);
                source += &format!(
                    "fn op_{name}({}) -> i64 {{\n    {}\n    {}\n}}\n",
                    place.params,
                    own(place.setup),
                    own(of)
                );
                main += &format!(
                    "    {{\n    {caller}\n    print(op_{name}({}));\n    }}\n",
                    place.args
                );
                test += &format!("    assert(op_{name}({}) == {value});\n", place.args);
                want.push(value.to_string());
            }
            if place.name != "vec" {
                tests += &(test + "}\n");
            }
        }
    }
    let source = format!("{source}\nfn main() -> i64 {{\n{main}    return 0;\n}}\n\n{tests}");
    (source.replace('T', ty), want)
}

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("field_value_{name}"));
    let path = dir.join(format!("{name}.mind"));
    std::fs::write(&path, source).expect("test program");
    path
}

fn mindc(args: &[&str], path: &Path) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .arg(path)
        .output()
        .expect("run mindc")
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

/// Build and test the program of each type.
fn fields_of(types: &[&str]) {
    for ty in types {
        let (source, want) = program(ty);
        assert!(!want.is_empty());
        let path = write(ty, &source);
        let bin = path.with_extension("bin");
        let out_arg = format!("--out={}", bin.display());
        let args = [
            "build",
            "--backend",
            "mlir",
            "--emit=binary",
            "--no-cache",
            &out_arg,
        ];
        let built = mindc(&args, &path);
        assert!(built.status.success(), "{ty}: {}", said(&built));
        let ran = Command::new(&bin).output().expect("run the program");
        let got = String::from_utf8_lossy(&ran.stdout);
        assert_eq!(
            got.split_whitespace().collect::<Vec<_>>(),
            want,
            "{ty}: build"
        );
        let tested = mindc(&["test"], &path);
        let text = said(&tested);
        assert!(tested.status.success(), "{ty}: test: {text}");
        let count = format!("{} passed", pairs(ty).len() * (PLACES.len() - 1));
        assert!(text.contains(&count), "{ty}: test: {text}");
    }
}

#[test]
fn fields_of_unsigned_types() {
    fields_of(&["u8", "u16", "u32", "u64", "usize"]);
}

#[test]
fn fields_of_signed_types() {
    fields_of(&["i8", "i16", "i32", "i64"]);
}

#[test]
fn fields_of_float_and_bool_types() {
    fields_of(&["f64", "bool"]);
}
