// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `math.exp(x)` and `math.pow(x, y)` after `import std.math;` and `import std.detmath;` are the
//! functions of std.detmath, also beside a function of the program with that name. A power of
//! integers is the one of the compiler.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test math_word_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused, tested};

const MATH: &str = "import std.math; import std.detmath;";
const EXP: &str = "fn exp(x: f64) -> f64 { return x * 0.0 + 77.0; }";
const POW: &str = "fn pow(x: f64, y: f64) -> f64 { return x * 0.0 + y * 0.0 + 77.0; }";
const WHOLE: &str = "fn pow(x: i64, y: i64) -> i64 { return 77; }";

/// `math.` names the module: a call of a function that std.detmath gives means that one, beside a
/// function of the file with the name, which the bare name means. `(name, the function of the file,
/// the body of main, what the program prints)`.
const WITH_ITS_MODULE: &[(&str, &str, &str, &str)] = &[
    (
        "exp",
        EXP,
        "print(math.exp(2.0) as i64); print(exp(2.0) as i64);",
        "7 77",
    ),
    (
        "pow",
        POW,
        "print(math.pow(2.0, 3.0) as i64); print(pow(2.0, 3.0) as i64);",
        "8 77",
    ),
    ("whole_path", EXP, "print(std.math.exp(2.0) as i64);", "7"),
    ("nested", EXP, "print(math.exp(math.exp(0.0)) as i64);", "2"),
    (
        "sine",
        "fn sin(x: f64) -> f64 { return 77.0; }",
        "print((math.sin(1.0) * 1000.0) as i64);",
        "841",
    ),
    (
        "other_types",
        WHOLE,
        "print(math.pow(2.0, 3.0) as i64); print(pow(2, 3));",
        "8 77",
    ),
    (
        "a_variable",
        POW,
        "let a: f64 = 2.0; print(math.pow(a, 3) as i64);",
        "8",
    ),
    (
        "of_a_call",
        POW,
        "print(math.pow(math.sqrt(4.0), 3.0) as i64);",
        "8",
    ),
    // Written numbers alone are a float power too.
    (
        "numbers",
        POW,
        "let y: f64 = math.pow(2, 3); print(y as i64);",
        "8",
    ),
    (
        "below_zero",
        POW,
        "let y = math.pow(2, -1); print((y * 100.0) as i64);",
        "50",
    ),
    (
        "above_i64",
        POW,
        "let y = math.pow(2, 64); print((y / 1000000.0) as i64);",
        "18446744073709",
    ),
    // Of integers it is the `pow` of the compiler, which 0.10.8 did not take here.
    (
        "integers",
        POW,
        "let a: i64 = 2; print(math.pow(a, 3)); print(math.pow(2, 3) + 1);",
        "8 9",
    ),
    (
        "in_an_i64",
        WHOLE,
        "let y: i64 = math.pow(2, 3); print(y);",
        "8",
    ),
    (
        "another_word",
        EXP,
        "print(detmath.exp(2.0) as i64); print(exp(2.0) as i64);",
        "7 77",
    ),
];

fn each<R: Sync>(rows: &[R], judge: impl Fn(&R) + Sync) {
    for few in rows.chunks(6) {
        std::thread::scope(|scope| {
            for row in few {
                scope.spawn(|| judge(row));
            }
        });
    }
}

fn main_of(items: &str, body: &str) -> String {
    format!("{items}\nfn main() -> i64 {{ {body} return 0; }}\n")
}

#[test]
fn a_call_with_the_word_math_means_the_function_of_std() {
    each(WITH_ITS_MODULE, |(name, own, body, prints)| {
        let main = main_of(&format!("{MATH}\n{own}"), body);
        gives(&format!("math_word_{name}"), &main, &[], prints);
    });
    // A function of a file that no import names, and one of an import, which would answer.
    let far: Files = &[(
        "util",
        "pub fn pow(x: f64, y: f64) -> f64 { return 55.0; }\n",
    )];
    let main = main_of(MATH, "print(math.pow(2.0, 3.0) as i64);");
    gives("math_word_of_a_neighbour", &main, far, "8");
    let beside = main_of(
        &format!("{MATH}\n{POW}"),
        "print(math.pow(2.0, 3.0) as i64);",
    );
    gives("math_word_of_both", &beside, far, "8");
    let main = main_of(
        MATH,
        "let a: i64 = 2; print(math.pow(a, 3)); print(math.pow(2, 3));",
    );
    gives("math_word_of_integers", &main, far, "8 8");
    let run = "#[test]\nfn t() { assert (math.pow(2.0, 3.0) as i64) == 8; }\n";
    tested("math_word_test", &format!("{MATH}\n{run}"), &[], 1);
    let far: Files = &[("util", "pub fn exp(x: f64) -> f64 { return 55.0; }\n")];
    let items = format!("{MATH} import util;");
    let main = main_of(&items, "print(math.exp(2.0) as i64);");
    refused(
        "math_word_of_an_import",
        &main,
        far,
        "E2002",
        "is a function of std",
    );
}

/// A power of written integers in the place of an integer, beside a float `pow` of the file: `(name,
/// the items beside it, the body of main, what the program prints)`.
const INTEGER_PLACES: &[(&str, &str, &str, &str)] = &[
    (
        "argument",
        "fn t(x: i64) -> i64 { return x; }",
        "print(t(math.pow(2, 3)));",
        "8",
    ),
    (
        "comparison",
        "",
        "if math.pow(2, 3) == 8 { print(1); }",
        "1",
    ),
    (
        "set",
        "",
        "let mut k: i64 = 0; k = math.pow(2, 3); print(k);",
        "8",
    ),
    (
        "field",
        "struct P { x: i64 }",
        "let p = P { x: math.pow(2, 3) }; print(p.x);",
        "8",
    ),
    (
        "index",
        "",
        "let v = [1, 2, 3, 4, 5, 6, 7, 8, 9]; print(v[math.pow(2, 3)]);",
        "9",
    ),
    (
        "branch",
        "",
        "let y: i64 = if 1 == 1 { math.pow(2, 3) } else { 0 }; print(y);",
        "8",
    ),
    (
        "last",
        "fn u(a: i64) -> i64 { if a == 1 { math.pow(2, 3) } else { 0 } }",
        "print(u(1));",
        "8",
    ),
    (
        "returned",
        "fn w() -> i64 { return math.pow(2, 3); }",
        "print(w());",
        "8",
    ),
    (
        "bound",
        "",
        "let mut i = 0; while i < math.pow(2, 3) { i = i + 1; } print(i);",
        "8",
    ),
    (
        "range",
        "",
        "let mut s = 0; for i in 0..math.pow(2, 3) { s = s + i; } print(s);",
        "28",
    ),
    ("shift", "", "print(1 << math.pow(2, 3));", "256"),
    (
        "added",
        "",
        "let mut k: i64 = 1; k += math.pow(2, 3); print(k);",
        "9",
    ),
    (
        "beside",
        "",
        "let a: i64 = 2; let y = a + math.pow(2, 3); print(y);",
        "10",
    ),
    (
        "element",
        "",
        "let v: [i64; 2] = [math.pow(2, 3), 1]; print(v[0]);",
        "8",
    ),
    (
        "matched",
        "",
        "let k: i64 = match math.pow(2, 3) { 8 => 5, _ => 6 }; print(k);",
        "5",
    ),
    (
        "constant",
        "const K: i64 = math.pow(2, 3);",
        "print(K);",
        "8",
    ),
    ("nested", "", "print(math.pow(math.pow(2, 2), 3));", "64"),
    // The place where the name is read decides.
    ("name", "", "let y = math.pow(2, 3); print(y);", "8"),
    (
        "name_index",
        "",
        "let y = math.pow(2, 1); let v = [1, 2, 3]; print(v[y]);",
        "3",
    ),
    (
        "name_of_name",
        "",
        "let y = math.pow(2, 3); let z = y + 1; print(z);",
        "9",
    ),
];

#[test]
fn a_power_of_written_integers_is_an_integer_in_the_place_of_one() {
    each(INTEGER_PLACES, |(name, items, body, prints)| {
        let main = main_of(&format!("{MATH}\n{POW}\n{items}"), body);
        gives(&format!("integer_place_{name}"), &main, &[], prints);
    });
}

/// The same under `mindc test`, where the function of the file answered: `(name, the function of
/// the file, the body of the test)`.
const TESTED: &[(&str, &str, &str)] = &[
    (
        "exp",
        EXP,
        "assert (math.exp(2.0) as i64) == 7; assert (exp(2.0) as i64) == 77;",
    ),
    (
        "pow",
        POW,
        "assert (math.pow(2.0, 3.0) as i64) == 8; assert (pow(2.0, 3.0) as i64) == 77;",
    ),
    (
        "numbers",
        POW,
        "let y: f64 = math.pow(2, 3); assert (y as i64) == 8;",
    ),
    (
        "integers",
        POW,
        "let a: i64 = 2; assert math.pow(a, 3) == 8;",
    ),
    (
        "written",
        POW,
        "let k: i64 = math.pow(2, 3); assert k == 8;",
    ),
];

#[test]
fn the_word_math_means_the_function_of_std_under_mindc_test() {
    each(TESTED, |(name, own, body)| {
        let main = format!("{MATH}\n{own}\n#[test]\nfn t() {{ {body} }}\n");
        tested(&format!("math_word_test_{name}"), &main, &[], 1);
    });
}

/// A name that each line reads two times is asked one time: 60 lines are no 2^60 questions.
#[test]
fn a_long_chain_of_names_behind_a_power_comes_to_an_end() {
    for (first, last, prints) in [
        ("math.pow(2, 0)", "a60", "1152921504606846976"),
        ("math.pow(2.0, 0.0)", "a60 as i64", "1152921504606846976"),
    ] {
        let step = |at: usize| format!("let a{} = a{at} + a{at};", at + 1);
        let steps: String = (0..60).map(step).collect();
        let body = format!("let a0 = {first}; {steps} print({last});");
        let main = main_of(&format!("{MATH}\n{POW}"), &body);
        gives(
            &format!("chain_{}", prints.len() + last.len()),
            &main,
            &[],
            prints,
        );
    }
}
