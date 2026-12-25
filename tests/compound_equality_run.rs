// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `==` and `!=` on a tuple, an `Option` and a `Result` compare by parts, on the compiled build and
//! in `mindc test`. They compared two addresses: `Some(4) == Some(4)` and `(1, 2) == (1, 2)` were
//! false, without a message.
//!
//! The table holds each form around each type of a part, and each form around each form. Its
//! answers come from `same` below, not from a compiler.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_equality_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both_true, assert_build, assert_wrong_program, eval_passes};

#[derive(Clone, Debug)]
enum Type {
    /// The name, and three values.
    Part(&'static str, [&'static str; 3]),
    Tuple(Vec<Type>),
    Array(Box<Type>),
    Option(Box<Type>),
    Result(Box<Type>, Box<Type>),
}

/// The number of a value of a part, or a variant (0 for the first one) with the parts.
#[derive(Clone, Debug)]
enum Value {
    One(usize),
    Parts(usize, Vec<Value>),
}

const MIN: &str = "0 - 9223372036854775807 - 1";
static PARTS: [Type; 11] = [
    Type::Part("i8", ["0 - 128", "0 - 1", "127"]),
    Type::Part("i16", ["0 - 32768", "0 - 1", "255"]),
    Type::Part("i32", ["0 - 2147483648", "0 - 1", "1"]),
    Type::Part("i64", [MIN, "0 - 1", "4294967295"]),
    Type::Part("u8", ["255", "0", "128"]),
    Type::Part("u16", ["65535", "255", "0"]),
    Type::Part("u32", ["4294967295", "0", "255"]),
    Type::Part("u64", ["9223372036854775807", "0", "4294967297"]),
    Type::Part("bool", ["true", "false", "false"]),
    Type::Part("String", ["\"ab\"", "\"\"", "\"ac\""]),
    Type::Part("Hue", ["Hue::Blue", "Hue::Red", "Hue::Green"]),
];
const DECLS: &str = "enum Hue { Red, Green, Blue }\n";

fn name(ty: &Type) -> String {
    match ty {
        Type::Part(name, _) => (*name).to_string(),
        Type::Tuple(parts) => {
            let parts: Vec<String> = parts.iter().map(name).collect();
            format!("({})", parts.join(", "))
        }
        Type::Array(of) => format!("[{}; 3]", name(of)),
        Type::Option(of) => format!("Option<{}>", name(of)),
        Type::Result(ok, err) => format!("Result<{}, {}>", name(ok), name(err)),
    }
}

/// Three values: the second and the third one differ from the first one in one place.
fn values(ty: &Type) -> [Value; 3] {
    let one = |variant, value: &Value| Value::Parts(variant, vec![value.clone()]);
    match ty {
        Type::Part(..) => [Value::One(0), Value::One(1), Value::One(2)],
        Type::Tuple(parts) => {
            let all: Vec<[Value; 3]> = parts.iter().map(values).collect();
            let first: Vec<Value> = all.iter().map(|v| v[0].clone()).collect();
            let (mut second, mut third) = (first.clone(), first.clone());
            *second.last_mut().expect("a part") = all[all.len() - 1][1].clone();
            third[0] = all[0][1].clone();
            [first, second, third].map(|parts| Value::Parts(0, parts))
        }
        Type::Array(of) => {
            let [a, b, c] = values(of);
            let (last, first) = ([&a, &a, &b], [&c, &a, &a]);
            [[&a, &a, &a], last, first]
                .map(|parts| Value::Parts(0, parts.into_iter().cloned().collect()))
        }
        Type::Option(of) => {
            let [a, b, _] = values(of);
            [one(0, &a), one(0, &b), Value::Parts(1, Vec::new())]
        }
        Type::Result(ok, err) => {
            let ([a, b, _], [e, ..]) = (values(ok), values(err));
            [one(0, &a), one(1, &e), one(0, &b)]
        }
    }
}

/// The type of part `at` of the variant `variant` of `ty`.
fn part(ty: &Type, variant: usize, at: usize) -> &Type {
    match ty {
        Type::Tuple(parts) => &parts[at],
        Type::Result(_, err) if variant == 1 => err,
        Type::Array(of) | Type::Option(of) | Type::Result(of, _) => of,
        Type::Part(..) => unreachable!("a part has no parts"),
    }
}

/// The reference: are two values equal, by the rule of the language?
fn same(ty: &Type, a: &Value, b: &Value) -> bool {
    match (ty, a, b) {
        (Type::Part(_, texts), Value::One(a), Value::One(b)) => texts[*a] == texts[*b],
        (_, Value::Parts(x, a), Value::Parts(y, b)) => {
            let pairs = a.iter().zip(b).enumerate();
            x == y
                && pairs.fold(true, |all, (at, (a, b))| {
                    all && same(part(ty, *x, at), a, b)
                })
        }
        _ => unreachable!("two values of one type"),
    }
}

fn text(ty: &Type, value: &Value) -> String {
    match (ty, value) {
        (Type::Part(_, texts), Value::One(at)) => format!("({})", texts[*at]),
        (Type::Tuple(types), Value::Parts(_, parts)) => {
            let parts: Vec<_> = types.iter().zip(parts).map(|(t, v)| text(t, v)).collect();
            format!("({})", parts.join(", "))
        }
        (Type::Array(of), Value::Parts(_, parts)) => {
            let parts: Vec<_> = parts.iter().map(|v| text(of, v)).collect();
            format!("[{}]", parts.join(", "))
        }
        (Type::Option(_), Value::Parts(1, _)) => "None".to_string(),
        (Type::Option(of), Value::Parts(_, parts)) => format!("Some({})", text(of, &parts[0])),
        (Type::Result(ok, _), Value::Parts(0, parts)) => format!("Ok({})", text(ok, &parts[0])),
        (Type::Result(_, err), Value::Parts(_, parts)) => format!("Err({})", text(err, &parts[0])),
        _ => unreachable!("a value of the type"),
    }
}

/// The function `t_<at>`: 0 when each pair of values of `ty` has its answer, for both operators.
/// `flip` plants a wrong answer for one pair.
fn table(at: usize, ty: &Type, flip: Option<usize>) -> String {
    let [a, b, c] = values(ty);
    let rows = [a.clone(), a, b, c];
    let mut out = format!("fn t_{at}() -> i64 {{\n    let mut m: i64 = 0;\n");
    for (row, value) in rows.iter().enumerate() {
        out += &format!("    let v{row}: {} = {};\n", name(ty), text(ty, value));
    }
    let (mut want, mut bit) = (0u64, 0);
    for (i, left) in rows.iter().enumerate() {
        for (j, right) in rows.iter().enumerate() {
            for (op, equal) in [("==", true), ("!=", false)] {
                out += &format!("    if v{i} {op} v{j} {{ m = m + {}; }}\n", 1u64 << bit);
                if (same(ty, left, right) == equal) != (flip == Some(bit)) {
                    want += 1 << bit;
                }
                bit += 1;
            }
        }
    }
    out + &format!("    if m == {want} {{ return 0; }}\n    return 1;\n}}\n")
}

/// `score()` is 1 when every table is right, else 10 and the place of the first wrong one.
fn program(types: &[Type], flip: Option<usize>) -> String {
    let mut out = DECLS.to_string();
    let mut calls = String::new();
    for (at, ty) in types.iter().enumerate() {
        let last = at + 1 == types.len();
        out += &table(at, ty, flip.filter(|_| last));
        calls += &format!("    if t_{at}() != 0 {{ return {}; }}\n", at + 10);
    }
    out + &format!("fn score() -> i64 {{\n{calls}    return 1;\n}}\n")
}

/// The five forms with one place for `ty` and, for a tuple and a `Result`, another part.
fn around(ty: &Type) -> Vec<Type> {
    let boxed = || Box::new(ty.clone());
    let other = || PARTS[3].clone();
    vec![
        Type::Tuple(vec![ty.clone(), other()]),
        Type::Tuple(vec![other(), ty.clone()]),
        Type::Option(boxed()),
        Type::Result(boxed(), Box::new(other())),
        Type::Result(Box::new(other()), boxed()),
    ]
}

/// Every type on both engines, then a control: with one wrong answer both see it.
fn assert_table(stem: &str, types: &[Type]) {
    for (at, types) in types.chunks(8).enumerate() {
        let stem = format!("eq_{stem}_{at}");
        assert_both_true(&stem, &program(types, None), &[]);
        let (stem, wrong) = (format!("{stem}_control"), program(types, Some(5)));
        assert!(!eval_passes(&stem, &wrong, &[], 1).0, "{stem}");
        let last = i64::try_from(types.len() + 9).expect("few types");
        assert_build(&stem, &wrong, &[], last);
    }
}

#[test]
fn every_form_around_every_type_of_a_part() {
    let types: Vec<Type> = PARTS.iter().flat_map(around).collect();
    assert_eq!(types.len(), 55);
    assert_table("one", &types);
}

/// The language compares two `[T; N]` by elements, and no build does it yet: each program holds the
/// answers of the language, and it is refused by name. A build that takes the form makes this test
/// red: then the types go to `assert_table`.
#[test]
fn a_fixed_array_is_refused_with_every_type_of_a_part() {
    let of = |ty: &Type| Type::Array(Box::new(ty.clone()));
    let mut types: Vec<Type> = PARTS.iter().map(of).collect();
    types.push(of(&Type::Part("f64", ["1.5", "0.0", "2.5"])));
    types.extend(around(&PARTS[3]).iter().map(of));
    types.extend(around(&of(&PARTS[3])));
    assert_eq!(types.len(), 22);
    for (at, ty) in types.into_iter().enumerate() {
        let main = program(&[ty], None);
        assert_wrong_program(&format!("eq_array_{at}"), &main, &[], "E2005");
    }
}

#[test]
fn every_form_around_every_form() {
    for part in [3, 4, 9] {
        let types: Vec<Type> = around(&PARTS[part]).iter().flat_map(around).collect();
        assert_eq!(types.len(), 25);
        assert_table(&format!("two_{part}"), &types);
    }
}

/// Nothing gives the type of `deflt(5)`, and nothing the one of a name in an arm that no value
/// reaches. Beside a number it is that number, and one name on both sides is one value.
#[test]
fn a_part_that_nothing_types_is_the_number_beside_it() {
    for (stem, body, expected) in [
        ("equal", "return yes(Some(deflt(5)) == Some(5));", 1),
        ("other", "return yes(Some(deflt(5)) == Some(6));", 0),
        ("right", "return yes(Some(6) != Some(deflt(5)));", 1),
        ("tuple", "return yes((deflt(5), 1) == (5, 1));", 1),
        ("second", "return yes((deflt(5), 1) == (5, 2));", 0),
        (
            "narrow",
            "let n: i32 = 0 - 5; return yes(Some(deflt(0 - 5)) == Some(n));",
            1,
        ),
        ("name", "let a = Some(deflt(5)); return yes(a == a);", 1),
        ("name_ne", "let a = (deflt(5), 2); return yes(a != a);", 0),
        (
            "family",
            "let mut a = Some(1); if 1 == 2 { a = Ok(2); } return yes(a == a);",
            1,
        ),
        (
            "dead_arm",
            "let o = Ok(5); return match o { Ok(v) => v, Err(e) => yes(Some(e) == Some(3)) };",
            5,
        ),
    ] {
        let main = format!(
            "fn deflt<T>(n: i64) -> T {{ return n; }}\n\
             fn yes(b: bool) -> i64 {{ if b {{ return 1; }} return 0; }}\n\
             fn score() -> i64 {{ {body} }}\n"
        );
        assert_build(&format!("eq_untyped_{stem}"), &main, &[], expected);
    }
}

/// The written comparison has the name of the file in its own name, and MLIR has no hyphen there.
#[test]
fn a_file_whose_name_has_a_hyphen_compares_by_parts() {
    let src = "fn main() -> i64 {\n    let p: Option<i64> = Some(4);\n    \
               let q: Option<i64> = Some(4);\n    if p == q { return 7; }\n    return 0;\n}\n";
    let status = common::legs::mlir_exit("compound_equality_run", "by-parts", src);
    assert!(matches!(status, Some(7) | None), "{status:?}");
}
