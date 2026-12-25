// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The comparison by parts stops no program for a type that it does not know.
//!
//! A path without a value, a unit in a payload, a type with the name of a type parameter, and a
//! function of another module with the name of an own one: each program here gives its right value,
//! or the comparison in it is refused by name.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test compound_equality_paths_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    assert_both, assert_build, assert_refused, assert_wrong_program, eval_passes,
};

const DECLS: &str = "enum H { U, W }\nstruct P { x: i64, y: i64 }\n\
    fn yes(b: bool) -> i64 { if b { return 7; } return 8; }\n\
    fn num(n: i64) -> i64 { return n; }\n\
    fn w(n: i64) { let x: i64 = n; }\n\
    fn g(n: i64) { if n > 0 { let x: i64 = n; } }\n\
    fn half(n: i64) { if n > 0 { n } }\n\
    fn zero(n: i64) { if n > 0 { 0 } else { 0 } }\n\
    fn both(n: i64) { if n > 0 { 5 } else { 6 } }\n\
    fn sum(n: i64) { if n < 1 { return 0; } return n + sum(n - 1); }\n\
    fn tag(n: i64) { if n > 0 { return H::U; } let x: i64 = n; }\n";

type Modules<'a> = &'a [(&'a str, &'a str)];

/// The program with `body` in `score`, and a `use` for each module.
fn program(decls: &str, body: &str, modules: Modules) -> String {
    let uses: String = modules.iter().map(|(m, _)| format!("use {m};\n")).collect();
    format!("{uses}{DECLS}{decls}\nfn score() -> i64 {{ {body} }}\n")
}

/// `mindc test` gives `score()` 7 and not 8. The build has no such program yet.
fn assert_eval(stem: &str, main: &str, modules: Modules) {
    let (ok, log) = eval_passes(stem, main, modules, 7);
    assert!(ok, "{stem}: mindc test must give 7:\n{log}");
    assert!(!eval_passes(&format!("{stem}_no"), main, modules, 8).0);
}

/// `f(n)` that gives `value` for `n > 0`, and else nothing.
fn on_one_path(value: &str) -> String {
    format!("fn f(n: i64) {{ if n > 0 {{ return {value}; }} let q: i64 = n; }}")
}

const SOME: &str = "return match f(5) { Some(v) => yes(v == 5), None => 9, };";

#[test]
fn a_value_of_one_path_keeps_its_type() {
    for (at, (value, body)) in [
        ("Some(n)", SOME),
        (
            "Some(n)",
            "return match f(5) { Some(v) => v + 2, None => 9, };",
        ),
        (
            "Some(n)",
            "let o: Option<i64> = f(5); return match o { Some(v) => yes(v == 5), None => 9, };",
        ),
        (
            "Ok(n)",
            "return match f(5) { Ok(v) => yes(v == 5), Err(e) => 9, };",
        ),
        ("(n, 2)", "let (a, b) = f(5); return yes(a == 5);"),
        ("(\"a\", 5)", "let (a, b) = f(1); return yes(b == 5);"),
        ("(\"a\", 5)", "let (a, b) = f(1); return b + 2;"),
    ]
    .iter()
    .enumerate()
    {
        let main = program(&on_one_path(value), body, &[]);
        assert_both(&format!("eq_path_{at}"), &main, &[], 7);
    }
    for (at, decls) in [
        "fn f(n: i64) { let mut i: i64 = 0; while i < 10 { if i == n { return Some(i); } i = i + 1; } }",
        "fn f(n: i64) { if n > 0 { return Some(n); } print(n); }",
        "fn f(n: i64) { if n > 0 { return Some(n); } assert n > 0; }",
        "fn f(n: i64) { if n > 0 { Some(n) } }",
        "fn f(n: i64) { let mut o = w(1); o = Some(n); return o; }",
    ]
    .iter()
    .enumerate()
    {
        let main = program(decls, SOME, &[]);
        assert_both(&format!("eq_path_end_{at}"), &main, &[], 7);
    }
    for (at, (value, body)) in [
        (
            "Some(5)",
            "return match f { Some(v) => yes(v == 5), None => 9, };",
        ),
        ("5", "return yes(f == 5);"),
        ("H::U", "return yes(f == H::U);"),
        ("(5, 1)", "let (a, b) = f; return yes(a == 5);"),
        ("w(1)", "return yes(f == ());"),
    ]
    .iter()
    .enumerate()
    {
        let body = format!("let k: i64 = 0; let f = if k > 0 {{ () }} else {{ {value} }}; {body}");
        let (stem, main) = (format!("eq_path_unit_{at}"), program("", &body, &[]));
        // `()` is no value of the other way, but beside a call that gives none it is one.
        if *value == "w(1)" {
            assert_build(&stem, &main, &[], 7);
        } else {
            assert_wrong_program(&stem, &main, &[], "E2001");
        }
    }
    // Each branch gives a value of one type: the right forms of the refused ones above.
    for (at, (first, value, body)) in TWO_BRANCHES.iter().enumerate() {
        let main = program("", &of_two_branches(first, value, body), &[]);
        assert_build(&format!("eq_path_both_{at}"), &main, &[], 7);
    }
    let vec = "fn f(n: i64) { if n > 0 { let mut v: Vec<i64> = vec_new(); v = vec_push(v, n); \
        return v; } let q: i64 = n; }";
    let main = program(vec, "let v = f(1); return vec_get(v, 0) + 6;", &[]);
    let main = format!("use std.vec;\n{main}");
    assert_both("eq_path_vec", &main, &[], 7);
    for (at, (value, body)) in [
        ("P { x: n, y: 2 }", "return yes(f(1).x == 1);"),
        ("P { x: n, y: 2 }", "let p = f(1); return p.x + 6;"),
        (
            "P { x: n, y: 2 }",
            "let p = f(1); let q = f(2); return yes(p.x < q.x);",
        ),
        ("(n, 2)", "let t = f(5); return yes(t.0 == 5);"),
        ("[n, 2]", "let a = f(1); return a[0] + 6;"),
    ]
    .iter()
    .enumerate()
    {
        let main = program(&on_one_path(value), body, &[]);
        assert_eval(&format!("eq_path_test_{at}"), &main, &[]);
    }
    let lib = format!("pub {}", on_one_path("Some(n)"));
    let modules: Modules = &[("lib_p", &lib)];
    let main = program("", &SOME.replace("f(5)", "lib_p.f(5)"), modules);
    assert_both("eq_path_module", &main, modules, 7);
}

/// The other branch, the value and the reader of an `if` that stands as a value.
#[rustfmt::skip]
const TWO_BRANCHES: [(&str, &str, &str); 4] = [
    ("None", "Some(5)", "return match f { Some(v) => yes(v == 5), None => 9, };"),
    ("0", "5", "return yes(f == 5);"),
    ("H::W", "H::U", "return yes(f == H::U);"),
    ("(0, 0)", "(5, 1)", "let (a, b) = f; return yes(a == 5);"),
];

/// `f` is the value of the branch that runs: `first` for `k > 0`, which this program is not.
fn of_two_branches(first: &str, value: &str, body: &str) -> String {
    format!("let k: i64 = 0; let f = if k > 0 {{ {first} }} else {{ {value} }}; {body}")
}

/// The value itself is an address or a number, so the whole of it does not compare.
#[test]
fn a_compound_of_one_path_does_not_compare() {
    for (at, (value, body, code)) in [
        ("Some(n)", "return yes(f(1) == Some(3));", "E2005"),
        ("(n, 2)", "return yes(f(1) == (1, 2));", "E2005"),
        (
            "Some(n)",
            "let o = f(1); return yes(o != Some(3));",
            "E2005",
        ),
        (
            "Some(n)",
            "let o: Option<i64> = f(5); return yes(o == Some(5));",
            "E2005",
        ),
        ("Some(n)", "return yes(f(5) == f(5));", "E2038"),
        (
            "P { x: n, y: 2 }",
            "return yes(f(1) == P { x: 1, y: 2 });",
            "E2005",
        ),
    ]
    .iter()
    .enumerate()
    {
        let main = program(&on_one_path(value), body, &[]);
        assert_wrong_program(&format!("eq_no_path_{at}"), &main, &[], code);
    }
    let main = program(
        "",
        "let k: i64 = 1; let x = if k > 0 { Some(3) }; return yes(x == Some(3));",
        &[],
    );
    assert_wrong_program("eq_no_path_let", &main, &[], "E2001");
}

/// `Ok(w(n))` for a declared `Result<(), E>` leaves the type of the error as it is declared.
#[test]
fn a_unit_in_a_payload_leaves_the_other_parts() {
    let run = |error: &str, value: &str, unit: &str| {
        format!(
            "fn run(n: i64) -> Result<(), {error}> {{ if n > 0 {{ return Err({value}); }} \
             return Ok({unit}); }}"
        )
    };
    let text = "return match run(1) { Ok(_) => 9, Err(e) => yes(e == \"bad\"), };";
    for unit in ["w(n)", "()"] {
        let main = program(&run("string", "\"bad\"", unit), text, &[]);
        assert_both(&format!("eq_part_unit_{}", unit.len()), &main, &[], 7);
    }
    let main = program(
        &run("string", "\"bad\"", "w(n)"),
        &text.replace("== \"bad\"", "== \"good\""),
        &[],
    );
    assert_both("eq_part_unit_other", &main, &[], 8);
    let e = |name: &str| format!("let {name} = match run(3) {{ Ok(_) => 0, Err(e) => e, }}; ");
    let two = format!("{}{}return yes(a == b);", e("a"), e("b"));
    let main = program(&run("i64", "n", "w(n)"), &two, &[]);
    assert_both("eq_part_unit_num", &main, &[], 7);
    for (at, body) in [
        "let r: Result<(), string> = Ok(w(1)); \
         return match r { Ok(_) => 7, Err(e) => yes(e == \"bad\"), };",
        "let t: ((), string) = (w(1), \"a\"); return yes(t.1 == \"a\");",
        "let t: ((), i64) = (w(1), 5); let v: ((), i64) = (w(2), 5); return yes(t.1 == v.1);",
    ]
    .iter()
    .enumerate()
    {
        let main = program("", body, &[]);
        assert_both(&format!("eq_part_let_{at}"), &main, &[], 7);
    }
    let main = program(
        "",
        "let t: ((), i64) = (w(1), 5); return yes(t.0 == ());",
        &[],
    );
    assert_build("eq_part_unit_itself", &main, &[], 7);
    let main = program("", "let x: () = w(1); return yes(x == 1);", &[]);
    assert_wrong_program("eq_part_unit_whole", &main, &[], "E2005");
}

/// Nothing says the type of the result of such a function, so it is no more than another one.
#[test]
fn a_result_of_one_path_beside_an_undeclared_one() {
    for (at, body) in [
        "return yes(half(0) == zero(1));",
        "return yes(half(5) == both(1));",
        "return yes(half(0) == sum(0));",
        "let x = half(0); let y = zero(1); return yes(x == y);",
        "let x = half(0); let y = half(0 - 1); return yes(&x == &y);",
        "let x = half(0); let y = half(0 - 1); let a = &x; let b = &y; return yes(a == b);",
    ]
    .iter()
    .enumerate()
    {
        let main = program("", body, &[]);
        assert_wrong_program(&format!("eq_open_{at}"), &main, &[], "E2038");
    }
    let rest = "fn rest(n: i64) { if n > 0 { n } else { 0 } }";
    for (at, body) in [
        "return yes(rest(5) == num(5));",
        "return yes(rest(5) == 5);",
        "let y: i64 = zero(1); return yes(rest(5) == y + 5);",
    ]
    .iter()
    .enumerate()
    {
        let main = program(rest, body, &[]);
        assert_both(&format!("eq_open_rest_{at}"), &main, &[], 7);
    }
    for (at, body) in [
        "return yes(half(5) == num(5));",
        "return yes(half(5) == 5);",
        "return yes(both(1) == both(2));",
        "let y: i64 = zero(1); return yes(half(5) == y + 5);",
        "let x = half(5); let y = num(5); return yes(&x == &y);",
        "let e = tag(1); return yes(&e == H::U);",
    ]
    .iter()
    .enumerate()
    {
        let main = program("", body, &[]);
        assert_both(&format!("eq_open_right_{at}"), &main, &[], 7);
    }
}

/// The type parameters of a function are its own: a type of the module has no part in them.
#[test]
fn a_type_with_the_name_of_a_type_parameter() {
    let own = "fn same<T>(x: T) -> T { return x; }\n\
        fn wrap<T>(x: T) -> Option<T> { return Some(x); }\n";
    let lib = own.replace("fn ", "pub fn ");
    let modules: Modules = &[("lib_t", &lib)];
    for (name, ty) in [
        ("bool", "type T = bool"),
        ("text", "type T = String"),
        ("struct", "struct T { v: i64 }"),
        ("enum", "enum T { A, B }"),
    ] {
        for (at, body) in [
            "let k: i64 = 2; return same(5) + k;",
            "return yes(same(5) == num(5));",
            "return match wrap(5) { Some(v) => v + 2, None => 9, };",
        ]
        .iter()
        .enumerate()
        {
            let stem = format!("eq_type_{name}_{at}");
            let main = program(&format!("{ty}\n{own}"), body, &[]);
            assert_both(&stem, &main, &[], 7);
            let there = body
                .replace("same(", "lib_t.same(")
                .replace("wrap(", "lib_t.wrap(");
            assert_eval(
                &format!("{stem}_there"),
                &program(ty, &there, modules),
                modules,
            );
        }
        let beside = format!("{ty}\n{lib}");
        let modules: Modules = &[("lib_t", &beside)];
        let main = program("", "let k: i64 = 2; return lib_t.same(5) + k;", modules);
        assert_eval(&format!("eq_type_{name}_beside"), &main, modules);
    }
}

/// `lib.f` is the function of `lib`, and what a call gives it says nothing about an own `f`.
#[test]
fn a_function_of_another_module_with_the_name_of_an_own_one() {
    let text: Modules = &[("lib_o", "pub fn on(n: i64) -> string { return \"a\"; }\n")];
    let number: Modules = &[("lib_o", "pub fn on(n: i64) -> i64 { return n; }\n")];
    let bare: Modules = &[("lib_o", "pub fn on(n: i64) { return n; }\n")];
    let record: Modules = &[(
        "lib_o",
        "pub struct S { x: i64 }\npub fn on(n: i64) -> S { return S { x: n }; }\n",
    )];
    let same: Modules = &[("lib_o", "pub fn on<T>(x: T) -> T { return x; }\n")];
    let own = "fn on(n: i64) -> P { return P { x: n, y: 2 }; }";
    let plain = "fn on(n: i64) -> i64 { return n; }";
    let minus = "fn on<T>(x: T) -> T { return -x; }";
    for (at, (decls, body, modules)) in [
        (own, "return lib_o.on(5) + 2;", number),
        (own, "return yes(lib_o.on(5) == lib_o.on(5));", number),
        (own, "return yes(on(5).x == lib_o.on(5));", number),
        (own, "return lib_o.on(5) + 2;", bare),
        (plain, "return yes(lib_o.on(5).x == 5);", record),
        (plain, "return yes(lib_o.on(5) == \"a\");", text),
        (
            minus,
            "return on(0 - 7) + yes(lib_o.on(P { x: 5, y: 1 }).x == 5) - 7;",
            same,
        ),
        (minus, "let c = lib_o.on(H::U); return on(0 - 7);", same),
    ]
    .iter()
    .enumerate()
    {
        for (pre, public) in ["", "pub "].iter().enumerate() {
            let main = program(&format!("{public}{decls}"), body, modules);
            assert_eval(&format!("eq_name_{at}_{pre}"), &main, modules);
        }
    }
    let wrong: Modules = &[(
        "lib_o",
        "pub fn on<T>(x: T) -> T { let y = x * 2; return x; }\n",
    )];
    let main = program("", "let c = lib_o.on(P { x: 5, y: 1 }); return 7;", wrong);
    assert_refused("eq_name_wrong", &main, wrong, &["E2005"]);
}

/// What the notes beside a fact are for: each of these programs reads one of them.
#[test]
fn a_note_on_a_fact_reaches_the_comparison() {
    let lib: Modules = &[("lib_v", "pub fn lw(n: i64) { let x: i64 = n; }\n")];
    let arm = |value: &str, body: &str| {
        format!(
            "let o: Option<i64> = Some(1); \
             let v = match o {{ Some(t) => {value}, None => lib_v.lw(0), }}; return yes({body});"
        )
    };
    for (at, (value, body)) in [("Some(t)", "v == Some(1)"), ("\"a\"", "v == \"a\"")]
        .iter()
        .enumerate()
    {
        let main = program("", &arm(value, body), lib);
        assert_eval(&format!("eq_note_arm_{at}"), &main, lib);
    }
    let same = "fn f<T>(t: T) -> i64 { return yes(t == t); }";
    let main = program(same, "return f(H::U) + f(w(1));", &[]);
    assert_wrong_program("eq_note_two", &main, &[], "E2005");
    let body = "let mut x = w(1); x = g(1); return yes(x == ());";
    let main = program("", body, &[]);
    assert_wrong_program("eq_note_assigned", &main, &[], "E2005");
}
