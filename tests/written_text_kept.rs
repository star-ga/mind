// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Texts of which a build kept only a part, or gave another value than the one that is
//! written, are refused with their place. Beside each refusal stands a right form of the same
//! text with its value.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::legs;

const TARGET: &str = "written_text_kept";

fn right(stem: &str, src: &str, want: i32) {
    let (rc, out) = legs::check(TARGET, stem, src);
    assert_eq!(rc, 0, "{stem}: mindc check refused the program:\n{out}");
    if let Some(code) = legs::mlir_exit(TARGET, stem, src) {
        assert_eq!(code, want, "{stem}: MLIR executable value");
    }
}

fn refused(stem: &str, src: &str, needle: &str) {
    let (rc, out) = legs::check(TARGET, stem, src);
    assert_eq!(rc, 1, "{stem}: want a refusal with status 1:\n{out}");
    assert!(out.contains(needle), "{stem}: no `{needle}` in:\n{out}");
}

fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{ {body} }}\n")
}

/// The refused body, a part of the message, the right body and its value.
const BODIES: [(&str, &str, &str, &str, i32); 8] = [
    (
        "digits",
        "let a: i64 = 10 000\n a",
        "two statements stand on one line",
        "let a: i64 = 10_000\n a - 9990",
        10,
    ),
    (
        "names",
        "let a: i64 = 4\n let b: i64 = 5\n let c: i64 = a b\n c",
        "two statements stand on one line",
        "let a: i64 = 4 let b: i64 = 5 a + b",
        9,
    ),
    (
        "radix",
        "let a: i64 = 0b102\n a",
        "two statements stand on one line",
        "let a: i64 = 0b101\n a",
        5,
    ),
    (
        "if_minus",
        "if 1 == 1 { 10 } else { 20 } - 3",
        "ends at its `}`",
        "(if 1 == 1 { 10 } else { 20 }) - 3",
        7,
    ),
    (
        "assert_bang",
        "assert!(1 == 1)\n 5",
        "is not an assert of MIND",
        "assert 1 == 1\n 5",
        5,
    ),
    (
        "below_i64",
        "let a: i64 = -9223372036854775809\n 1",
        "the smallest `i64`",
        "let a: i64 = -9223372036854775808\n if a < 0 { 3 } else { 4 }",
        3,
    ),
    (
        "suffix",
        "let a: i64 = 300u8 as i64\n a",
        "outside the values of `u8`",
        "let a: i64 = 255u8 as i64\n a - 250",
        5,
    ),
    (
        "if_no_else",
        "let r: i64 = if 1 == 0 { 5 }\n r",
        "an `if` without `else` has no value",
        "let r: i64 = if 1 == 0 { 5 } else { 6 }\n r",
        6,
    ),
];

#[test]
fn a_body_that_loses_a_part_is_refused() {
    for (stem, wrong, needle, fixed, want) in BODIES {
        refused(&format!("{stem}_wrong"), &main_of(wrong), needle);
        right(stem, &main_of(fixed), want);
    }
}

/// The declarations, the refused body, a part of the message, the right body and its value.
const PROGRAMS: [(&str, &str, &str, &str, &str, i32); 4] = [
    (
        "argument_names",
        "fn sub(a: i64, b: i64) -> i64 { a - b }\n",
        "sub(b = 1, a = 10)",
        "stands where `a` is taken",
        "sub(a = 10, b = 1)",
        9,
    ),
    (
        "const_that_prints",
        "fn g() -> i64 { print(1); 3 }\nconst F: i64 = g();\n",
        "F + F",
        "is worked out at each use",
        "3 + 3",
        6,
    ),
    (
        "extern_const",
        "extern const T: [i64; 4];\n",
        "T[1]",
        "is an `extern const`",
        "4",
        4,
    ),
    (
        "trait_method",
        "trait K { fn m(self, a: i64) -> i64 }\nstruct S { s: i64 }\n\
         impl K for S { fn m(self) -> i64 { self.s } }\n",
        "let v: S = S { s: 5 }\n v.m()",
        "differs from the method of the trait",
        "5",
        5,
    ),
];

#[test]
fn a_form_against_its_declaration_is_refused() {
    for (stem, declarations, wrong, needle, fixed, want) in PROGRAMS {
        let wrong = format!("{declarations}{}", main_of(wrong));
        refused(&format!("{stem}_wrong"), &wrong, needle);
        // The refused declaration goes with the refused body.
        let declarations = match stem {
            "const_that_prints" | "extern_const" | "trait_method" => "",
            _ => declarations,
        };
        right(stem, &format!("{declarations}{}", main_of(fixed)), want);
    }
    // Fewer names than a returned tuple has parts take the first ones.
    let three = "fn three() -> (i64, i64, i64) { (1, 2, 3) }\n";
    let two = format!("{three}{}", main_of("let (a, b) = three()\n a + b"));
    right("fewer_names", &two, 3);
    // An attribute that is one letter away from a known one is a warning.
    let near = "let mut t: i64 = 0\n #[colapse] for i in 0..4 { t = t + i }\n t";
    right("attribute", &main_of(near), 6);
}

const RESULT: &str = "type R = Result<i64, i64>;\n\
    fn g(x: i64) -> R { if x > 3 { return Err(x) } Ok(x) }\n";

#[test]
fn a_question_mark_takes_the_family_of_the_function() {
    let alias = format!(
        "{RESULT}fn f(x: i64) -> R {{ let v: i64 = g(x)?; Ok(v + 1) }}\n\
         fn main() -> i64 {{ match f(1) {{ Ok(v) => v, Err(e) => e, }} }}\n"
    );
    right("alias", &alias, 2);
    let closure = format!(
        "{RESULT}fn f(x: i64) -> R {{ let c: i64 = 1\n let h = |c; x: i64| -> i64 {{ let v: i64 = \
         g(x + c)?; v }}\n Ok(h(x)) }}\nfn main() -> i64 {{ 0 }}\n"
    );
    refused("in_a_closure", &closure, "cannot stand in a closure");
    let invariant = "invariant lim { ok(x: i64): Option<i64> { let v = g(x)?; Some(v) } }\n\
        fn g(x: i64) -> Option<i64> { Some(x) }\n\
        fn main() -> i64 { match lim.ok(5) { Some(v) => v, None => 0, } }\n";
    right("in_an_invariant", invariant, 5);
}

#[test]
fn a_line_end_and_a_match_statement() {
    let index = main_of("let a: [i64; 3] = [1, 2, 3]\n a[\n 1\n ]");
    right("index", &index, 2);
    let minus = main_of("let r: i64 = 8\n match r { _ => { }, }\n -r");
    right("match_minus", &minus, 248);
    // The mark of the statement stays behind the statements of an arm.
    let arms = "let mut r: i64 = 8\n match r { 8 => { r = 9 }, _ => { r = 7 }, }";
    right("match_minus_arms", &main_of(&format!("{arms}\n -r")), 247);
    // On the line of its `}` it is an operand, and this one has no value.
    let same_line = main_of(&format!("{arms} -r"));
    refused(
        "match_minus_same_line",
        &same_line,
        "a value is needed here",
    );
    // With values it is an operand, as before.
    let value = main_of("let k: i64 = 0\n (match k { 0 => 5, _ => 6, }) - 2");
    right("match_value_minus", &value, 3);
    // A constant whose function changes nothing keeps its value.
    let pure = "fn g() -> i64 { 3 }\nconst F: i64 = g();\nfn main() -> i64 { F + F }\n";
    right("const_of_a_call", pure, 6);
    // `"abc".len()` is no call of a function that only ends in `_len`.
    for (stem, function) in [
        (
            "method_suffix",
            "fn report_len(x: i64) -> i64 { print(x)\n return x }",
        ),
        ("method_builtin", "fn show_len() { print(\"x\") }"),
    ] {
        let src = format!(
            "{function}\nconst N: i64 = \"abc\".len()\n{}",
            main_of("N + N")
        );
        right(stem, &src, 6);
    }
    let own = "struct Pt { n: i64 }\nfn pt_step(p: Pt) -> i64 { print(p.n)\n p.n }\n\
        const N: i64 = Pt { n: 3 }.step()\n";
    refused(
        "method_of_the_record",
        &format!("{own}{}", main_of("N + N")),
        "is worked out at each use",
    );
    let export = "export enum E { A, B }\nfn main() -> i64 { 0 }\n";
    refused("export_enum", export, "write `pub enum E");
}

/// A call in the place of `op=` runs one time, also when it changes something.
#[test]
fn a_call_in_the_place_of_op_assign_runs_one_time() {
    let own = "fn at(i: i64) -> i64 { let mut t: [i64; 2] = [0, 0]\n t[0] = i\n t[0] }\n";
    let own = format!(
        "{own}{}",
        main_of("let mut a: [i64; 2] = [1, 2]\n a[at(1)] += 5\n a[1]")
    );
    right("place_own_array", &own, 7);
    let copy = "fn step(t: [i64; 2]) -> i64 { t[0] = t[0] + 1\n t[0] }\n";
    let body = "let p: [i64; 2] = [0, 0]\n let mut a: [i64; 2] = [1, 2]\n a[step(p)] += 5\n a[1]";
    right("place_copy", &format!("{copy}{}", main_of(body)), 7);
    let record = "struct P { n: i64 }\nfn step(p: P) -> i64 { p.n = p.n + 1\n p.n }\n\
        fn twice(p: P) -> i64 { step(p) }\n";
    let body =
        "let p: P = P { n: 0 }\n let mut a: [i64; 2] = [1, 2]\n a[twice(p)] += 5\n a[1] * 10 + p.n";
    right("place_record", &format!("{record}{}", main_of(body)), 71);
    let step = "fn step(p: i64) -> i64 { __mind_store_i64(p, __mind_load_i64(p) + 1); 1 }\n";
    let body = "let p: i64 = __mind_alloc(8)\n __mind_store_i64(p, 0)\n \
        let mut a: [i64; 2] = [1, 2]\n a[step(p)] += 5\n a[1] + __mind_load_i64(p)";
    right("place_with_a_call", &format!("{step}{}", main_of(body)), 8);
}

/// The first parameter of a method is the receiver: it has the type of the `impl`, whatever
/// type the signature of the trait names there.
const RECEIVERS: &str = "struct P { v: i64 }\nstruct Q { v: i64 }\n\
    trait G { fn add(p: P, a: i64) -> i64 }\n\
    impl G for P { fn add(p: P, x: i64) -> i64 { return p.v + x; } }\n";

#[test]
fn the_receiver_of_a_method_has_the_type_of_the_impl() {
    let body = "let p = P { v: 3 }; let q = Q { v: 5 }; return p.add(4) + q.add(2);";
    let fixed = "impl G for Q { fn add(q: Q, x: i64) -> i64 { return q.v * x; } }\n";
    right(
        "receiver_by_type",
        &format!("{RECEIVERS}{fixed}{}", main_of(body)),
        17,
    );
    for (stem, method) in [
        (
            "wrong_receiver",
            "fn add(r: i32, x: i64) -> i64 { return x; }",
        ),
        (
            "wrong_second",
            "fn add(q: Q, x: i32) -> i64 { return q.v; }",
        ),
        ("wrong_result", "fn add(q: Q, x: i64) -> i32 { return 1; }"),
    ] {
        let src = format!("{RECEIVERS}impl G for Q {{ {method} }}\n{}", main_of("0"));
        refused(stem, &src, "differs from the method of the trait");
        refused(stem, &src, "E2001");
    }
}

/// A first parameter that repeats the trait is no receiver: a call by the link name gives it.
#[test]
fn a_function_of_an_impl_without_a_receiver_stays() {
    let number = "struct Q { v: i64 }\ntrait G { fn make(v: i64) -> i64 }\n\
        impl G for Q { fn make(v: i64) -> i64 { return v + 1; } }\n";
    let src = format!("{number}{}", main_of("return q_make(4);"));
    right("no_receiver_number", &src, 5);
    let record = "struct P { v: i64 }\nstruct Q { v: i64 }\ntrait G { fn from(p: P) -> i64 }\n\
        impl G for Q { fn from(p: P) -> i64 { return p.v; } }\n";
    let src = format!(
        "{record}{}",
        main_of("let p = P { v: 9 }; return q_from(p);")
    );
    right("no_receiver_record", &src, 9);
}

#[test]
fn a_type_of_a_module_is_not_compared_with_a_bare_name() {
    let util = "pub struct Q { w: i64 }\npub fn mk(w: i64) -> Q { return Q { w: w }; }\n";
    let main = "import util;\ntrait G { fn add(self, a: util.Q) -> i64 }\nstruct P { v: i64 }\n\
        impl G for P { fn add(self, x: Q) -> i64 { return self.v + x.w; } }\n\
        fn score() -> i64 { let p = P { v: 3 }; return p.add(util.mk(4)); }";
    common::project_parity::assert_build("trait_module_type", main, &[("util", util)], 7);
}

/// A method call gives the receiver as the first argument: its function must take that record.
#[test]
fn a_method_that_takes_another_record_is_refused_at_the_call() {
    let records = "struct P { a: i64, v: i64 }\nstruct Q { v: i64 }\n\
        trait G { fn add(p: P, a: i64) -> i64 }\n\
        impl G for Q { fn add(p: P, x: i64) -> i64 { return p.v + x; } }\n\
        fn q_get(p: &P) -> i64 { return p.v; }\nfn id(x: i64) -> i64 { return x; }\n";
    let calls = [
        ("other_return", "return q.add(2);"),
        ("other_no_argument", "return q.get();"),
        ("other_argument", "return id(q.add(2));"),
        ("other_if", "if q.add(2) > 0 { return 1; }\n return 0;"),
        (
            "other_while",
            "let mut i: i64 = 0\n while i < 2 { i = i + q.add(2); }\n return i;",
        ),
    ];
    for (stem, body) in calls {
        let body = format!("let q = Q {{ v: 5 }};\n {body}");
        let src = format!("{records}{}", main_of(&body));
        refused(stem, &src, "is called on a `Q`, but the first parameter of");
        refused(stem, &src, "is a `P`");
        refused(stem, &src, "E2001");
    }
}

/// The same record by value or by reference, and a field of the name, stay.
#[test]
fn a_method_of_its_own_record_and_a_field_that_is_called_stay() {
    let q = "struct P { a: i64, v: i64 }\nstruct Q { v: i64 }\n";
    for (stem, item, call, want) in [
        (
            "own_reference",
            "fn q_get(p: &Q) -> i64 { return p.v; }\n",
            "q.get()",
            5,
        ),
        (
            "own_value",
            "fn q_add(p: Q, x: i64) -> i64 { return p.v + x; }\n",
            "q.add(2)",
            7,
        ),
        (
            "field_number",
            "fn q_v(p: P) -> i64 { return p.a; }\n",
            "q.v()",
            5,
        ),
    ] {
        let body = format!("let q = Q {{ v: 5 }};\n return {call};");
        right(stem, &format!("{q}{item}{}", main_of(&body)), want);
    }
    let record = "struct P { a: i64, v: i64 }\nstruct Q { get: P }\n\
        fn q_get(p: P) -> i64 { return p.v; }\n";
    let body = "let q = Q { get: P { a: 1, v: 6 } };\n let x: P = q.get();\n return x.v;";
    right("field_record", &format!("{record}{}", main_of(body)), 6);
    let util = "pub struct Q { v: i64 }";
    let main = "import util;\nfn q_get(p: util.Q) -> i64 { return p.v; }\n\
        fn score() -> i64 { let q = Q { v: 5 }; return q.get(); }";
    common::project_parity::assert_build("own_module_type", main, &[("util", util)], 5);
}
