// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A plain enum in 0.10: no variant holds a value, and the number of each one is its place. A
//! program that takes such a value as a number was right in 0.10.6, so it keeps its value here.
//! Each other enum is refused at the same places, because its value runs as another number. Its
//! order stays where the numbers rise with the places, and so does each other operator and place
//! that gives for the places of all values what it gives for their numbers.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test plain_enum_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_build, assert_wrong_program, eval_passes};
use common::{require_mindc, scratch_dir};
use std::process::Command;

const DECLS: &str = "enum E { X, Y, Z }\nenum Q { A = 0, B = 1, C = 2 }\nenum T { No, Yes }\n\
    struct S { k: i64, e: E }\nconst KX: i64 = E::Y;\nconst K1: i64 = 1;\nconst K7: i64 = K1 + 6;\n\
    fn id(x: i64) -> i64 { return x; }\n\
    fn mk(x: i64) -> E { if x > 0 { return E::Z; } return E::Y; }\n\
    fn num(e: E) -> i64 { return match e { E::X => 10, E::Y => 11, E::Z => 12, }; }\n\
    fn flag(x: i64) -> T { if x > 0 { return T::Yes; } return T::No; }\n\
    fn give(x: i64) -> i64 { return mk(x); }\nfn back(x: i64) -> E { return x; }\n";

/// The body of a function and its value in 0.10.6.
type Row = (&'static str, i64);

/// `score()` is 1 when every row has its value, else 10 and the place of the first wrong row.
fn of_rows(decls: &str, rows: &[Row]) -> String {
    let (mut main, mut calls) = (decls.to_string(), String::new());
    for (at, (body, value)) in rows.iter().enumerate() {
        main += &format!("fn r{at}() -> i64 {{ {body} }}\n");
        calls += &format!("if r{at}() != ({value}) {{ return {}; }}\n", at + 10);
    }
    main + &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n")
}

fn assert_rows(stem: &str, decls: &str, modules: Modules, rows: &[Row]) {
    let main = of_rows(decls, rows);
    assert_build(stem, &main, modules, 1);
    // The interpreter has no number for a variant and says so; the check refuses nothing.
    let (ok, log) = eval_passes(stem, &main, modules, 1);
    assert!(ok || log.contains("unsupported"), "{stem}\n{log}");
}

fn assert_refused(decls: &str, modules: Modules, rows: &[(&str, &str, &str)]) {
    for (stem, code, body) in rows {
        let main = format!("{decls}fn score() -> i64 {{ {body} }}");
        assert_wrong_program(stem, &main, modules, code);
    }
}

/// Whether the build of the program `main` writes a file, and what it says.
fn build(stem: &str, main: &str) -> (bool, String) {
    let dir = scratch_dir("plain_enum").join(stem);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), main).expect("source");
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .args(["--out=image", "main.mind"])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    let log = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    (out.status.success(), log)
}

#[test]
fn a_number_type_takes_a_value_of_a_plain_enum() {
    let rows = [
        ("let x: i64 = E::Y; return x;", 1),
        ("let x: i64 = Q::C; return x;", 2),
        ("return give(1);", 2),
        ("return id(E::Z);", 2),
        ("let s = S { k: E::Z, e: E::X }; return s.k;", 2),
        ("let a: [i64; 3] = [E::X, E::Y, E::Z]; return a[2];", 2),
        ("let mut x: i64 = 5; x = E::Z; return x;", 2),
        ("let t: (i64, i64) = (1, E::Z); return t.1;", 2),
        ("return KX;", 1),
        ("let x: u8 = E::Z; return x as i64;", 2),
        (
            "let mut a: array<i64> = [1]; a.push(mk(1)); return a[1];",
            2,
        ),
        ("let a: [i64; 3] = [5, 6, 7]; return a[mk(0)];", 6),
        ("let x = if id(1) > 0 { E::Z } else { 5 }; return x;", 2),
        (
            "let mut n: i64 = 0; for i in 0..E::Z { n = n + 1; } return n;",
            2,
        ),
        ("return match mk(1) { 0 => 20, 2 => 22, _ => 23, };", 22),
        ("if mk(1) { return 3; } return 4;", 3),
        ("let e: E = 1; return num(e);", 11),
        ("return num(1) + num(K1);", 22),
        ("let mut e = E::X; e = 2; return num(e);", 12),
        ("let mut e: E = E::X; e = id(2); return num(e);", 12),
        ("return num(back(2));", 12),
        ("let s = S { k: 1, e: 2 }; return num(s.e);", 12),
        ("let a: [E; 2] = [0, 2]; return num(a[1]);", 12),
        ("return num(T::Yes);", 11),
        // 7 is the number of no variant: the last arm takes it, as in 0.10.6.
        ("return match id(7) { E::X => 10, E::Y => 11, _ => 9, };", 9),
        ("return match 7 { E::X => 10, _ => 9, };", 9),
        (
            "let n: i64 = 1; return match n { E::X => 10, E::Y => 11, _ => 9, };",
            11,
        ),
        (
            "let n = if id(1) == 1 { E::Y } else { T::No }; return n + 1;",
            2,
        ),
        (
            "let b: bool = flag(1); if b == true { return 3; } return 4;",
            3,
        ),
    ];
    assert_rows("plain_places", DECLS, &[], &rows);
}

#[test]
fn an_operator_and_a_cast_take_a_value_of_a_plain_enum() {
    let rows = [
        ("return (E::Z as f64 + 0.5) as i64;", 2),
        ("let e = mk(1); let x = e as f64; return x as i64;", 2),
        ("let e = mk(1); let x = e as f32; return x as i64;", 2),
        ("if E::Y == T::Yes { return 3; } return 4;", 3),
        ("if E::Y != T::Yes { return 3; } return 4;", 4),
        ("if T::Yes < E::Z { return 3; } return 4;", 3),
        ("if E::Y == 1 { return 3; } return 4;", 3),
        ("let n = id(2); if n == mk(1) { return 3; } return 4;", 3),
        ("if E::Y != 1 { return 3; } return 4;", 4),
        ("if E::X < E::Y && E::Z >= mk(1) { return 3; } return 4;", 3),
        ("if mk(1) < 2 { return 3; } return 4;", 4),
        ("let e = mk(1); return e + 1;", 3),
        ("return E::Z * 4 - E::Y;", 7),
        ("let e = mk(1); return (e << 2) | 1;", 9),
        ("return 9 + (-mk(1));", 7),
        ("let v: i64 = -E::Y; return v + 2;", 1),
        ("return (-E::Y as i64) + 2;", 1),
        ("if !E::X && (E::Z || 0 == 1) { return 3; } return 4;", 3),
        ("return num(1 as E);", 11),
        ("let n = id(2); return num(n as E);", 12),
        ("return num(K1 as E) + num((1 + 1) as E);", 23),
        ("if (1 as Q) == Q::B { return 3; } return 4;", 3),
        ("return num(T::Yes as E);", 11),
    ];
    assert_rows("plain_operators", DECLS, &[], &rows);
}

/// A plain enum in a place of a number compares there as the number, also beside a comparison by
/// parts.
#[test]
fn a_plain_enum_stands_beside_a_comparison_by_parts() {
    let decls = format!("{DECLS}fn deflt<T>(n: i64) -> T {{ return n; }}\n");
    let rows = [
        // False in 0.10.6, which compared two addresses.
        (
            "let t: (i64, i64) = (E::Y, 1); if t == (1, 1) { return 3; } return 4;",
            3,
        ),
        // A type that the compiler does not find is no reason for a refusal.
        ("let x = deflt(1); return num(x as E);", 11),
        (
            "let o = Ok(1); return match o { Ok(v) => num(v as E), Err(e) => num(e as E), };",
            11,
        ),
    ];
    assert_build("plain_beside_parts", &of_rows(&decls, &rows), &[], 1);
}

#[test]
fn a_constant_that_is_the_number_of_no_variant_has_no_cast() {
    let lib = "pub const K9: i64 = 9;\npub enum L { X, Y }\n";
    let decls = format!("use lib_a;\n{DECLS}");
    let rows = [
        ("out", "E2016", "return num(7 as E);"),
        ("out_next", "E2016", "return num(3 as E);"),
        ("out_minus", "E2016", "return num((-1) as E);"),
        ("out_sum", "E2016", "return num((2 + 1) as E);"),
        ("out_name", "E2016", "return num(K7 as E);"),
        ("out_import", "E2016", "return num(lib_a.K9 as E);"),
        ("out_enum", "E2016", "let l = 2 as lib_a.L; return 1;"),
        ("more_variants", "E2016", "let t = mk(1) as T; return 1;"),
        ("text", "E2016", "return num(\"a\" as E);"),
        (
            "record",
            "E2016",
            "let s = S { k: 1, e: E::X }; return num(s as E);",
        ),
    ];
    assert_refused(&decls, &[("lib_a", lib)], &rows);
    // A local with the name of a constant is no constant.
    let rows = [("let K7 = id(1); return num(K7 as E);", 11)];
    assert_rows("local_name", DECLS, &[], &rows);
}

/// These gave another number than the source says, or lost bits, without a message.
#[test]
fn every_other_enum_is_refused_as_a_number() {
    let decls = format!(
        "{DECLS}enum N {{ A = 5, B }}\nenum R {{ A = 1, B = 0 }}\nenum W {{ V(i64), U }}\n\
         fn no(x: i64) -> N {{ if x > 0 {{ return N::B; }} return N::A; }}\n"
    );
    let rows = [
        ("n_place", "E2001", "let x: i64 = N::A; return x;"),
        ("n_result", "E2001", "return N::A;"),
        ("n_float", "E2016", "return (N::A as f64) as i64;"),
        ("n_to", "E2016", "let e = 5 as N; return 1;"),
        ("n_equal", "E2004", "if N::A == 5 { return 1; } return 0;"),
        ("r_less", "E2005", "if R::A < R::B { return 1; } return 0;"),
        ("n_plus", "E2005", "let e = no(1); return e + 1;"),
        ("n_minus", "E2005", "let v: i64 = -N::A; return v + 2;"),
        ("w_minus", "E2005", "let v: i64 = -W::V(4); return v + 2;"),
        ("w_place", "E2001", "let x: i64 = W::U; return x;"),
        ("w_float", "E2016", "return (W::U as f64) as i64;"),
        ("w_to", "E2016", "let e = 1 as W; return 1;"),
        (
            "w_equal",
            "E2005",
            "if W::V(1) == 1 { return 1; } return 0;",
        ),
        ("w_plus", "E2005", "let e = W::V(4); return e + 1;"),
        // 2 is no `bool`: `b == true` was false.
        ("to_bool", "E2001", "let b: bool = mk(1); return 1;"),
        (
            "two_enums",
            "E2004",
            "if N::A == E::X { return 1; } return 0;",
        ),
        ("n_number", "E2001", "let e: N = 5; return 1;"),
        ("more_variants", "E2001", "let t: T = mk(1); return 1;"),
        // No line reads the place of the value: it is refused all the same.
        ("parts_unread", "E2001", "let e: E = W::V(3); return 1;"),
        (
            "list_unread",
            "E2001",
            "let l: array<T> = [mk(1)]; return 1;",
        ),
        (
            "pattern_other",
            "E2001",
            "return match flag(1) { E::Y => 1, _ => 0, };",
        ),
        // The arm read the record at the address 7.
        (
            "w_pattern",
            "E2001",
            "return match 7 { W::V(x) => x, W::U => 0, };",
        ),
        // A constant that is the number of no variant gave no arm of the `match`.
        ("number_for_enum", "E2001", "return num(7);"),
        ("name_for_enum", "E2001", "return num(K7);"),
        ("minus_for_enum", "E2001", "let e: E = -1; return 1;"),
        ("sum_for_enum", "E2001", "let e: E = 1 + 2; return 1;"),
        (
            "result_for_enum",
            "E2001",
            "let s = S { k: 1, e: 3 }; return 1;",
        ),
    ];
    assert_refused(&decls, &[], &rows);
    let names: Vec<String> = (0..300).map(|i| format!("V{i}")).collect();
    let big = format!("enum H {{ {} }}\n", names.join(", "));
    let rows = [("narrow", "E2001", "let x: u8 = H::V299; return 1;")];
    assert_refused(&big, &[], &rows);
}

/// Each of the four orders of each pair of `variants` with their numbers, where `path` names the
/// enum: `score()` is 1 when all of them are those of the numbers.
fn orders(decls: &str, path: &str, variants: &[(&str, i64)]) -> String {
    type Order = fn(&i64, &i64) -> bool;
    let all: [(&str, &str, Order); 4] = [
        ("lt", "<", i64::lt),
        ("le", "<=", i64::le),
        ("gt", ">", i64::gt),
        ("ge", ">=", i64::ge),
    ];
    let (mut main, mut calls, mut at) = (decls.to_string(), String::new(), 9);
    for (name, symbol, order) in all {
        main += &format!(
            "fn {name}(a: {path}, b: {path}) -> i64 {{ if a {symbol} b {{ return 1; }} return 0; }}\n"
        );
        for (a, left) in variants {
            for (b, right) in variants {
                at += 1;
                let wanted = i64::from(order(left, right));
                calls += &format!(
                    "if {name}({path}::{a}, {path}::{b}) != {wanted} {{ return {at}; }}\n"
                );
            }
        }
    }
    main + &format!("fn score() -> i64 {{\n{calls}return 1;\n}}\n")
}

/// The build compares two places. That is the order of the numbers when they rise in the list.
#[test]
fn an_enum_whose_numbers_rise_keeps_its_order() {
    let lib = "pub enum M { A = 4, B, C = 9 }\n";
    let twin = "pub enum M { A, B = 7, C = 70 }\n";
    let here = "enum P { Low = 1, Mid = 5, High = 9 }\n";
    let minus = "enum N { A = -5, B = 3 }\n";
    let three = [("A", 4), ("B", 5), ("C", 9)];
    let none: Modules = &[];
    let one: Modules = &[("lib_a", lib)];
    let two: Modules = &[("lib_a", lib), ("lib_b", twin)];
    let imports = "use lib_a;\nuse lib_b;\n";
    for (stem, decls, path, variants, modules) in [
        (
            "rising",
            here,
            "P",
            &[("Low", 1), ("Mid", 5), ("High", 9)][..],
            none,
        ),
        ("rising_minus", minus, "N", &[("A", -5), ("B", 3)], none),
        ("rising_import", "use lib_a;\n", "lib_a.M", &three, one),
        ("rising_first", imports, "lib_a.M", &three, two),
        (
            "rising_second",
            imports,
            "lib_b.M",
            &[("A", 0), ("B", 7), ("C", 70)],
            two,
        ),
    ] {
        let main = orders(decls, path, variants);
        assert_build(stem, &main, modules, 1);
        // The interpreter has no order of two variants and says so; the check refuses nothing.
        let (ok, log) = eval_passes(stem, &main, modules, 1);
        assert!(ok || log.contains("unsupported"), "{stem}\n{log}");
    }
    let decls = format!("{here}const KM: P = P::Mid;\n");
    let rows = [
        ("if P::Low < KM && KM < P::High { return 3; } return 4;", 3),
        ("if KM > P::High || KM <= P::Low { return 3; } return 4;", 4),
    ];
    assert_rows("rising_constant", &decls, &[], &rows);
}

/// The places rise and the numbers do not: the order was the other one, without a message.
#[test]
fn an_enum_whose_numbers_do_not_rise_has_no_order() {
    let lib = "pub enum M { A = 4, B = 2 }\n";
    let decls = "use lib_a;\nenum F { Low = 9, Mid = 5, High = 1 }\nenum G { A = 1, B = 9, C = 5 }\n\
        enum P { Low = 1, Mid = 5 }\nenum Q { Low = 2, Mid = 5 }\n";
    let rows = [
        (
            "falling",
            "E2005",
            "if F::Low < F::High { return 1; } return 0;",
        ),
        (
            "falling_least",
            "E2005",
            "if F::Mid >= F::Mid { return 1; } return 0;",
        ),
        (
            "falling_last",
            "E2005",
            "if G::A < G::B { return 1; } return 0;",
        ),
        (
            "falling_import",
            "E2005",
            "if lib_a.M::A > lib_a.M::B { return 1; } return 0;",
        ),
        (
            "rising_two",
            "E2005",
            "if P::Low < Q::Mid { return 1; } return 0;",
        ),
    ];
    assert_refused(decls, &[("lib_a", lib)], &rows);
    let equal = "enum P { Low = 1, Mid = 5, High = 5 }\n";
    let rows = [(
        "equal",
        "E2720",
        "if P::Mid < P::High { return 1; } return 0;",
    )];
    assert_refused(equal, &[], &rows);
}

/// The places and the numbers of an enum give one answer here for each of its values, so the program
/// was right in 0.10.6. One other value is enough for a refusal.
#[test]
fn an_answer_that_is_right_for_each_value_stays() {
    let decls = "enum Z { Ok = 0, Bad = 5, Worse = 9 }\nenum Y { No = 0, Yes = 5 }\n\
        enum H { A = 1, B = 2, C = 3 }\nenum J { A = 1, B = 2, C = 3 }\nenum V { Yes = 1, No = 0 }\n\
        enum E { A, B, C }\n\
        fn z(n: i64) -> Z { if n == 0 { return Z::Ok; } if n == 1 { return Z::Bad; } return Z::Worse; }\n\
        fn y(n: i64) -> Y { if n == 0 { return Y::No; } return Y::Yes; }\n\
        fn h(n: i64) -> H { if n == 0 { return H::A; } if n == 1 { return H::B; } return H::C; }\n\
        fn j(n: i64) -> J { if n == 0 { return J::A; } return J::C; }\n\
        fn num(e: Z) -> i64 { return match e { Z::Ok => 10, Z::Bad => 11, Z::Worse => 12, }; }\n\
        fn bit(b: bool) -> i64 { if b { return 1; } return 0; }\n\
        fn yes(b: bool) -> i64 { if b == true { return 1; } return 0; }\n";
    let rows = [
        ("if z(0) { return 4; } if z(1) { return 3; } return 5;", 3),
        ("return bit(!z(0)) * 4 + bit(!z(1)) * 2 + bit(!z(2));", 4),
        ("return bit(z(0) && 1 == 1) * 2 + bit(z(2) && 1 == 1);", 1),
        ("return bit(z(0) || 1 == 2) * 2 + bit(z(1) || 1 == 2);", 1),
        (
            "return bit(z(0) == 0) * 4 + bit(z(1) == 0) * 2 + bit(0 == z(2));",
            4,
        ),
        (
            "return bit(z(0) != 0) * 4 + bit(z(1) != 0) * 2 + bit(z(2) != 0);",
            3,
        ),
        (
            "return bit(z(0) > 0) * 4 + bit(z(1) > 0) * 2 + bit(0 < z(2));",
            3,
        ),
        (
            "return bit(z(0) < 1) * 4 + bit(z(1) <= 0) * 2 + bit(z(2) == 77);",
            4,
        ),
        ("return yes(y(0)) * 2 + yes(y(1));", 1),
        ("let b: bool = y(1); if b { return 3; } return 4;", 3),
        ("return (h(2) - h(0)) * 10 + (h(1) - h(2)) + 5;", 24),
        (
            "return bit(h(0) == j(0)) * 4 + bit(h(1) == j(0)) * 2 + bit(h(2) >= j(1));",
            5,
        ),
        ("let e: Z = 0; return num(e);", 10),
        ("let mut e = z(2); e = 0; return num(e);", 10),
        ("return num(0 as Z);", 10),
        ("let e: H = j(1); return h(2) - e;", 0),
    ];
    assert_rows("each_value", decls, &[], &rows);
    let rows = [
        (
            "assigned_number",
            "E2001",
            "let mut e = z(2); e = 5; return num(e);",
        ),
        ("truth_first", "E2001", "if h(0) { return 1; } return 0;"),
        ("truth_not", "E2005", "return bit(!h(0));"),
        ("truth_and", "E2005", "return bit(h(0) && 1 == 1);"),
        ("null_first", "E2004", "return bit(h(0) == 0);"),
        ("number_between", "E2004", "return bit(z(1) == 5);"),
        ("number_place", "E2004", "return bit(z(1) == 1);"),
        (
            "number_any",
            "E2004",
            "let n = num(z(1)); return bit(z(1) == n);",
        ),
        ("order_between", "E2005", "return bit(z(1) < 5);"),
        ("minus", "E2005", "return z(2) - z(1);"),
        ("plus", "E2005", "return h(2) + h(1);"),
        ("two_tables", "E2004", "return bit(z(1) == h(1));"),
        ("bool_three", "E2001", "return yes(z(2));"),
        ("bool_turned", "E2001", "return yes(V::Yes);"),
        ("bool_first", "E2001", "return yes(j(0));"),
        ("constant", "E2001", "let e: Z = 5; return num(e);"),
        ("constant_place", "E2016", "return num(1 as Z);"),
        ("other_table", "E2001", "let e: Z = h(1); return num(e);"),
        ("text", "E2001", "return yes(E::C);"),
    ];
    assert_refused(decls, &[], &rows);
    let main = format!("{decls}fn main() -> i64 {{ return yes(E::C); }}\n");
    let (ok, log) = build("bool_text", &main);
    let text =
        "expected a `bool`, as `e == E::A` or a `match` gives, and this is a value of the type `E`";
    assert!(!ok && log.contains(text), "{log}");
}

/// Two modules declare an enum of one name: the places move by one number, a distance does not.
#[test]
fn the_distance_of_two_values_of_a_moved_enum_stays() {
    let lib = "pub enum L { X, Y, Z }\npub fn ma() -> L { return L::Z; }\n";
    let modules = [("lib_a", lib), ("lib_b", lib)];
    let decls = "use lib_a;\nuse lib_b;\n";
    let rows = [("return lib_a.ma() - lib_a.L::X;", 2)];
    assert_rows("moved_distance", decls, &modules, &rows);
    let rows = [("moved_other", "E2005", "return lib_a.L::X - lib_b.L::X;")];
    assert_refused(decls, &modules, &rows);
}

#[test]
fn an_imported_plain_enum_is_one_too() {
    let lib = "pub enum L { X, Y, Z }\npub enum M { A = 4, B }\npub fn mt() -> L { return L::Z; }\n\
        pub fn nt(l: L) -> i64 { return match l { L::X => 10, L::Y => 11, L::Z => 12, }; }\n";
    let modules = [("lib_a", lib)];
    let rows = [
        ("let x: i64 = lib_a.mt(); return x;", 2),
        ("return lib_a.mt() + 1;", 3),
        ("return (lib_a.mt() as f64) as i64;", 2),
        ("return lib_a.nt(1 as lib_a.L);", 11),
        ("if lib_a.mt() == 2 { return 3; } return 4;", 3),
        ("if lib_a.L::X < lib_a.mt() { return 3; } return 4;", 3),
    ];
    assert_rows("imported", "use lib_a;\n", &modules, &rows);
    let rows = [("imported_n", "E2001", "let x: i64 = lib_a.M::A; return x;")];
    assert_refused("use lib_a;\n", &modules, &rows);
}

/// Two modules declare an enum of one name: a value of it ran as 4294967298 and not as 2. The
/// order of two values is right.
#[test]
fn a_plain_enum_whose_name_two_modules_declare_is_no_number() {
    let lib = "pub enum L { X, Y, Z }\npub fn ma() -> L { return L::Z; }\n";
    let other = "pub enum L { X, Y, Z }\npub fn mb() -> L { return L::Z; }\n";
    let modules = [("lib_a", lib), ("lib_b", other)];
    let decls = "use lib_a;\nuse lib_b;\n";
    let rows = [
        ("moved_place", "E2001", "let x: i64 = lib_a.ma(); return x;"),
        ("moved_plus", "E2005", "return lib_b.mb() + 1;"),
        (
            "moved_equal",
            "E2004",
            "if lib_a.ma() == 2 { return 1; } return 0;",
        ),
        (
            "moved_less",
            "E2005",
            "if lib_a.ma() < 3 { return 1; } return 0;",
        ),
        (
            "moved_less_right",
            "E2005",
            "if 3 < lib_a.ma() { return 1; } return 0;",
        ),
        ("moved_float", "E2016", "return (lib_a.ma() as f64) as i64;"),
        ("moved_to", "E2016", "let l = 1 as lib_a.L; return 1;"),
    ];
    assert_refused(decls, &modules, &rows);
    let rows = [
        ("if lib_a.L::X < lib_a.ma() { return 3; } return 4;", 3),
        ("return lib_b.mb() as i64;", 2),
    ];
    assert_rows("moved", decls, &modules, &rows);
}

/// The address of a struct and of a part of one is a number that a program may give to a function,
/// store and count on.
#[test]
fn the_address_of_a_part_is_a_number() {
    let decls = "use std.vec;\nstruct P { x: i64, y: i64 }\nenum W { V(i64), U }\n\
        fn mk() -> P { return P { x: 5, y: 8 }; }\nfn rd(a: i64) -> i64 { return __mind_load_i64(a); }\n\
        fn at(p: P, n: i64) -> i64 { return p + n * 8; }\nfn plain(p: P) -> i64 { return p; }\n\
        fn read(p: P) -> i64 { let q = p + 8; return __mind_load_i64(q); }\n";
    let rows = [
        ("return read(mk());", 8),
        (
            "let p = mk(); let q: i64 = p + 8; return __mind_load_i64(q);",
            8,
        ),
        (
            "let p = mk(); let q = (p as i64) + 8; return __mind_load_i64(q);",
            8,
        ),
        (
            "let p = mk(); let q: i64 = p; return __mind_load_i64(q + 8);",
            8,
        ),
        (
            "let p = mk(); let q = p + 4; let z = q + 4; return __mind_load_i64(z);",
            8,
        ),
        (
            "let p = mk(); let q = p + 8; __mind_store_i64(q, 9); return p.y;",
            9,
        ),
        (
            "let p = mk(); let mut q: i64 = p; let mut n: i64 = 0; let mut i: i64 = 0;\n\
             while i < 2 { n = n + __mind_load_i64(q); q = q + 8; i = i + 1; } return n;",
            13,
        ),
        ("let p = mk(); return rd(p + 8);", 8),
        ("let p = mk(); let q = p + 8; return rd(q);", 8),
        ("let p = mk(); return rd((p as i64) + 8);", 8),
        ("let p = mk(); return rd(p as i64) + rd(p);", 10),
        ("let p = mk(); return rd(at(p, 1)) + rd(plain(p));", 13),
        (
            "let mut q: i64 = 0; let p = mk(); q = p + 8; return rd(q);",
            8,
        ),
        ("let p = mk(); let q = p + 8; return 1;", 1),
        ("let p = mk(); let q = p + 8; return q - p;", 8),
        (
            "let p = mk(); let q: i64 = p; let z: i64 = p; return q - z;",
            0,
        ),
        ("let p = mk(); if p { return 7; } return 8;", 7),
        ("let t = (3, 4); return rd((t as i64) + 8);", 4),
        // The name holds another number later.
        (
            "let p = mk(); let mut q: i64 = p; q = rd(q); print(q); return q;",
            5,
        ),
        (
            "let p = mk(); let e = p + 16; let mut q = p + 0; let mut n: i64 = 0;\n\
             while q < e { n = n + rd(q); q = q + 8; } return n;",
            13,
        ),
        (
            "let v = vec_push(vec_new(), W::V(4)); let h = vec_get(v, 0);\n\
             return match h { W::V(x) => x, W::U => 0, };",
            4,
        ),
    ];
    assert_rows("address", decls, &[], &rows);
    let rows = [
        (
            "address_moved",
            "E2001",
            "let mut p = mk(); p = p + 8; return p.x;",
        ),
        (
            "address_moved_typed",
            "E2001",
            "let mut p: P = mk(); p = p + 8; return p.x;",
        ),
        (
            "address_less",
            "E2005",
            "if mk() < mk() { return 1; } return 0;",
        ),
        (
            "address_number",
            "E2005",
            "if 5 < mk() { return 1; } return 0;",
        ),
        ("address_two", "E2005", "return mk() - mk();"),
        ("address_narrow", "E2001", "let q: i32 = mk(); return 1;"),
        ("address_bool", "E2001", "let q: bool = mk(); return 1;"),
        ("address_enum", "E2001", "let q: i64 = W::V(4); return q;"),
    ];
    assert_refused(decls, &[], &rows);
    // The address itself is no value that a program shows. For an address that is not a literal
    // that is a warning, also on the straight line of `main`, and the program is built.
    for (stem, body) in [
        ("shown", "let p = mk(); print(p + 8); return 1;"),
        (
            "shown_name",
            "let p = mk(); let q: i64 = p; print(q); return 1;",
        ),
        ("shown_cast", "let p = mk(); print(p as i64); return 1;"),
        ("status", "let p = mk(); return p;"),
        ("status_sum", "let p = mk(); let q = p + 8; return q;"),
    ] {
        let main = format!("{decls}fn main() -> i64 {{ {body} }}\n");
        let (ok, log) = build(stem, &main);
        assert!(ok && log.contains("value_change"), "{stem}\n{log}");
    }
}

/// A type parameter hides a type of its name in the declaration of its function, and nowhere else.
#[test]
fn a_type_parameter_hides_a_type_of_its_name() {
    let decls = "struct T { v: i64 }\nenum U { A, B }\nenum W { P(i64), Q }\ntype G = T;\n\
        fn same<T>(x: T) -> T { return x; }\nfn unit<U>(x: U) -> U { return x; }\n\
        fn boxed<W>(x: W) -> W { return x; }\nfn alias<G>(x: G) -> G { return x; }\n\
        fn wrap<T>(x: T) -> Option<T> { return Some(x); }\n\
        fn inc<T>(x: T) -> T { return x + 1; }\nfn own(x: i64) -> T { return T { v: x }; }\n";
    let rows = [
        ("return same(5) + 1;", 6),
        ("let y: i64 = same(5); return y + 1;", 6),
        ("return unit(5) + 1;", 6),
        ("return boxed(5) + 1;", 6),
        ("return alias(5) + 1;", 6),
        ("return inc(5);", 6),
        ("return match wrap(5) { Some(v) => v + 1, None => 0, };", 6),
        ("return own(5).v;", 5),
    ];
    assert_rows("type_parameter", decls, &[], &rows);
    let rows = [
        ("given_a_struct", "E2005", "return same(T { v: 5 }) * 2;"),
        ("the_type_itself", "E2005", "return own(5) * 2;"),
    ];
    assert_refused(decls, &[], &rows);
    // The build has no lowering for a generic function of another module; the interpreter runs it.
    let lib = "pub struct T { v: i64 }\npub fn same<T>(x: T) -> T { return x; }\n";
    let main = "use lib_a;\nstruct T { w: i64 }\nfn score() -> i64 { return lib_a.same(5) + 1; }";
    let (ok, log) = eval_passes("imported_parameter", main, &[("lib_a", lib)], 6);
    assert!(ok, "{log}");
}
