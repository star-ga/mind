// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name that names nothing, or names something that cannot stand there, is refused with its
//! place. Each program here was accepted: it printed another value, changed a constant or
//! stopped a build.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test names_refused_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{legs, project_parity};

const T: &str = "names_refused_run";

/// `(case, items and the body of main, code, place, text of the report)`.
type Refused = (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
);

const PATHS: &[Refused] = &[
    (
        "no_function_of_vec",
        "fn main() -> i64 {\n    let mut v: array<i64> = Vec::new();\n    v.push(3);\n    v.len()\n}\n",
        "E2003",
        "2:29",
        "`Vec::new` names nothing",
    ),
    (
        "no_enum",
        "fn main() -> i64 {\n    let x: i64 = Nope::Thing;\n    print(x);\n    0\n}\n",
        "E2002",
        "2:18",
        "`Nope::Thing` names nothing",
    ),
    (
        "no_variant_of_option",
        "fn f(o: Option) -> i64 {\n    match o { Option::None => 1, Option::Some(x) => x }\n}\n\
         fn main() -> i64 {\n    let o: Option = Option::Nonee;\n    print(f(o));\n    0\n}\n",
        "E2008",
        "5:21",
        "unknown variant `Nonee` of enum `Option`",
    ),
    (
        "no_variant_behind_an_alias",
        "enum E { A, B }\ntype F = E;\nfn main() -> i64 {\n    let x = F::Cee;\n    0\n}\n",
        "E2008",
        "4:13",
        "unknown variant `Cee` of enum `E`",
    ),
    (
        "no_enum_in_a_pattern",
        "enum E { A, B }\nfn main() -> i64 {\n    let y: i64 = match E::A {\n        \
         Nope::A => 1,\n        _ => 2,\n    };\n    y\n}\n",
        "E2002",
        "4:9",
        "`Nope::A` names nothing",
    ),
    (
        "no_enum_in_a_call",
        "fn main() -> i64 {\n    let y = Nope::A(3);\n    0\n}\n",
        "E2003",
        "2:13",
        "`Nope::A` names nothing",
    ),
    (
        "a_struct_has_no_member",
        "struct S { a: i64 }\nfn main() -> i64 {\n    let x: i64 = S::a;\n    x\n}\n",
        "E2002",
        "3:18",
        "`S::a` names nothing",
    ),
    (
        "a_scalar_has_no_member",
        "fn main() -> i64 {\n    let x: i64 = i64::MAX;\n    x\n}\n",
        "E2002",
        "2:18",
        "`i64::MAX` names nothing",
    ),
];

const CONSTANTS: &[Refused] = &[
    (
        "assigned",
        "const K: i64 = 5;\nfn a1() -> i64 {\n    K = 7;\n    K\n}\n\
         fn main() -> i64 {\n    print(a1());\n    print(K);\n    0\n}\n",
        "E2009",
        "3:5",
        "cannot assign to `K`: `K` is a constant",
    ),
    (
        "assigned_no_semicolon",
        "const N: i64 = 5\nfn val() -> i64 {\n    N = 6\n    N\n}\n\
         fn main() -> i64 {\n    print(val());\n    0\n}\n",
        "E2009",
        "3:5",
        "cannot assign to `N`: `N` is a constant",
    ),
    (
        "changed_in_place",
        "const K: i64 = 5;\nfn main() -> i64 {\n    K += 1;\n    K\n}\n",
        "E2009",
        "3:5",
        "cannot assign to `K`",
    ),
    (
        "assigned_after_the_binding_ended",
        "const K: i64 = 5;\nfn main() -> i64 {\n    if K > 0 {\n        let K: i64 = 1;\n    }\n    \
         K = 2;\n    K\n}\n",
        "E2009",
        "6:5",
        "cannot assign to `K`",
    ),
];

const TYPES: &[Refused] = &[
    (
        "a_struct_name",
        "struct P { x: i64 }\nfn main() -> i64 {\n    let x: i64 = P;\n    print(x);\n    0\n}\n",
        "E2002",
        "3:18",
        "`P` is a struct, not a value",
    ),
    (
        "an_enum_name",
        "enum E { A, B }\nfn main() -> i64 {\n    let x = E;\n    0\n}\n",
        "E2002",
        "3:13",
        "`E` is an enum, not a value",
    ),
    (
        "a_shape_name",
        "fn main() -> i64 {\n    let t = tensor.zeros(f32, (undefined_n, 2));\n    print(1);\n    \
         0\n}\n",
        "E2002",
        "2:32",
        "unknown identifier `undefined_n`",
    ),
];

fn all_refused(kind: &str, rows: &[Refused]) {
    let mut wrong = Vec::new();
    for (case, src, code, place, needle) in rows {
        let stem = format!("{kind}_{case}");
        let (status, out) = legs::check(T, &stem, src);
        let at = format!("{stem}.mind:{place}:");
        if status != 1 || !out.contains(code) || !out.contains(&at) || !out.contains(needle) {
            wrong.push(format!("{case}: status {status}\n{out}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_path_that_names_nothing_is_refused() {
    all_refused("path", PATHS);
}

#[test]
fn a_constant_is_not_assigned() {
    all_refused("constant", CONSTANTS);
}

#[test]
fn a_name_that_is_no_value_is_refused() {
    all_refused("type", TYPES);
}

/// The build refuses them too: no image and no panic.
#[test]
fn the_build_refuses_them() {
    let rows = [
        ("build_path", PATHS[0].1, PATHS[0].4),
        ("build_constant", CONSTANTS[0].1, CONSTANTS[0].4),
        ("build_type", TYPES[0].1, TYPES[0].4),
    ];
    for (stem, src, needle) in rows {
        let main = src.replace("fn main() -> i64 {", "fn score() -> i64 {");
        project_parity::assert_refused(stem, &main, &[], &[needle]);
    }
}

/// `mindc test` of one file refuses them too.
#[test]
fn the_test_run_refuses_them() {
    let rows = [PATHS[0], PATHS[1], CONSTANTS[0], TYPES[0]];
    for (case, src, _, _, needle) in rows {
        let body = src.replace("fn main() -> i64 {", "fn score() -> i64 {");
        let test = format!("{body}#[test]\nfn runs() {{\n    let got: i64 = score();\n}}\n");
        let (status, out) = legs::eval_test(T, &format!("evaluator_{case}"), &test);
        assert!(
            status != 0 && out.contains(needle),
            "{case}: {status}\n{out}"
        );
    }
}

/// `sqrt` takes a float; an integer built a call of a function that does not exist.
#[test]
fn sqrt_of_an_integer_is_refused() {
    let src = "fn val() -> i64 {\n    let n: i64 = 16;\n    let r: i64 = sqrt(n);\n    r\n}\n\
               fn main() -> i64 {\n    print(val());\n    0\n}\n";
    let row = ("sqrt", src, "E2027", "3:23", "write `sqrt(n as f64)`");
    all_refused("float", &[row]);
    let right = "fn main() -> i64 {\n    let n: i64 = 16;\n    let r: f64 = sqrt(n as f64);\n    \
                 r as i64\n}\n";
    let (status, out) = legs::check(T, "float_right", right);
    assert_eq!(status, 0, "{out}");
    if let Some(got) = legs::mlir_exit(T, "float_right_run", right) {
        assert_eq!(got, 4);
    }
}

/// The same forms where the name does name something.
const RIGHT: &[(&str, &str, i32)] = &[
    (
        "variants",
        "enum E { A, B(i64), C { x: i64 } }\nfn f(e: E) -> i64 {\n    \
         match e { E::A => 1, E::B(v) => v, E::C { x } => x }\n}\nfn main() -> i64 {\n    \
         let a = E::A;\n    let o: Option = Option::None;\n    let n = match o { \
         Option::None => 10, Option::Some(v) => v };\n    \
         f(a) + f(E::B(2)) + f(E::B(3)) + f(E::C { x: 4 }) + n\n}\n",
        20,
    ),
    (
        "constants",
        "const K: i64 = 5;\nfn shadow() -> i64 {\n    let mut K: i64 = 1;\n    K = K + 1;\n    K\n}\n\
         fn param(K: i64) -> i64 {\n    K = K + 3;\n    K\n}\n\
         fn main() -> i64 {\n    shadow() + param(1) + K\n}\n",
        11,
    ),
    (
        "records",
        "struct P { x: i64 }\nfn main() -> i64 {\n    let P: i64 = 2;\n    let p = P { x: 4 };\n    \
         p.x + P\n}\n",
        6,
    ),
    (
        "a_variant_with_the_name_of_a_struct",
        "struct Dot { x: i64 }\nenum S { Dot, Line }\nfn main() -> i64 {\n    let s: S = S::Dot;\n    \
         let d = Dot { x: 3 };\n    match s { S::Dot => d.x, S::Line => 9 }\n}\n",
        3,
    ),
];

#[test]
fn the_right_forms_run() {
    let mut wrong = Vec::new();
    for (case, src, want) in RIGHT {
        let (status, out) = legs::check(T, &format!("right_{case}"), src);
        if status != 0 {
            wrong.push(format!("{case}: check\n{out}"));
            continue;
        }
        match legs::mlir_exit(T, &format!("right_{case}_run"), src) {
            Some(got) if got != *want => wrong.push(format!("{case}: {got}, not {want}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Forms that stay accepted by the check: a function of a type, a list of the language, a
/// variant behind an alias and a dimension that a type annotation declares.
#[test]
fn the_check_keeps_the_other_forms() {
    let rows = [
        (
            "associated",
            "struct T { a: i64 }\nfn f() {\n    let a = T::mk();\n}\n",
        ),
        (
            "alias",
            "enum E { A, B(i64) }\ntype F = E;\nfn f() {\n    let a = F::A;\n    let b = F::B(3);\n}\n",
        ),
        (
            "dimensions",
            "const N: i64 = 5;\nfn f(n: i64, x: tensor<f32[batch, 2]>) {\n    \
             let a = tensor.zeros(f32, (N, 2));\n    let b = tensor.zeros(f32, (n, 2));\n    \
             let c = tensor.zeros(f32, (batch, 2));\n    \
             let d: tensor<f32[M, 2]> = tensor.zeros(f32, (M, 2));\n}\n",
        ),
    ];
    for (case, src) in rows {
        let (status, out) = legs::check(T, &format!("kept_{case}"), src);
        assert_eq!(status, 0, "{case}: {out}");
    }
}

/// The members of an imported module are no paths that name nothing.
#[test]
fn an_imported_name_runs() {
    let util = "pub const K: i64 = 40\npub enum E { A, B }\n\
               pub fn pick(e: E) -> i64 {\n    match e { E::A => 1, E::B => 2 }\n}\n";
    let main =
        "use util;\nfn score() -> i64 {\n    util::K + util.pick(E::B) + util.pick(util.E::A)\n}\n";
    project_parity::assert_both("imported_names", main, &[("util", util)], 43);
}
