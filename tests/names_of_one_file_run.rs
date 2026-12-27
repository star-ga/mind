// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name means in one file: an argument that is written with a name, a second declaration
//! of a name, a literal as a name, a variant of another enum in a pattern, a function with the
//! name of a variant, and a name that looks like one of the compiler.
//!
//! Mutants, each one turns its test red: `misnamed` that finds nothing; `twice::allowed` that
//! allows each pair; `twice::keyword` without `true`; `bare_patterns::other_enum` that gives
//! `None`; `own_variant::check` that returns at once;
//! `of_variant` without `function`; `of_compiler` without the variants; the arm name of `match_names::set_apart` without its mark;
//! `hidden_function` that gives `None`; `link_names::method_call` without `of_std`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused, warned};

/// A function `main` with this body, which returns 0.
fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{ {body} return 0; }}\n")
}

const F: &str = "fn f(a: i64, b: i64) -> i64 { return a * 10 + b; }\n";
const P_F: &str =
    "struct P { x: i64 }\nfn p_f(p: P, a: i64, b: i64) -> i64 { return a * 10 + b; }\n";
const T_F: &str = "struct P { x: i64 }\ntrait T { fn f(p: P, a: i64, b: i64) -> i64; }\nimpl T for P { fn f(p: P, a: i64, b: i64) -> i64 { return a * 10 + b; } }\n";
const OTHER: Files = &[(
    "other",
    "pub fn f(a: i64, b: i64) -> i64 { return a * 10 + b; }\n",
)];

#[test]
fn the_name_of_an_argument_is_the_name_of_the_parameter_at_its_place() {
    let method = "let p = P { x: 1 }; print(p.f(ARGS));";
    let rows: [(&str, &str, &str, Files); 5] = [
        ("function", F, "print(f(ARGS));", &[]),
        ("method", P_F, method, &[]),
        ("trait", T_F, method, &[]),
        ("import", "import other;\n", "print(other.f(ARGS));", OTHER),
        ("bare_import", "import other;\n", "print(f(ARGS));", OTHER),
    ];
    for (row, head, body, files) in rows {
        let with = |args: &str| format!("{head}{}", main_of(&body.replace("ARGS", args)));
        gives(&format!("named_{row}"), &with("a=1, b=2"), files, "12");
        gives(&format!("unnamed_{row}"), &with("1, 2"), files, "12");
        let said = "the argument named `b` stands where `a` is taken";
        refused(
            &format!("swapped_{row}"),
            &with("b=1, a=2"),
            files,
            "E1107",
            said,
        );
    }
    let wrong = format!(
        "{T_F}{}",
        main_of("let p = P { x: 1 }; print(p.f(q=1, r=2));")
    );
    refused("named_unknown", &wrong, &[], "E1107", "`q`");
    let closure = |name: &str| {
        main_of(&format!(
            "let k: i64 = 2; let f = |k; x: i64| -> i64 {{ x * k }}; print(f({name}=4));"
        ))
    };
    gives("named_closure", &closure("x"), &[], "8");
    refused("misnamed_closure", &closure("y"), &[], "E1107", "`y`");
}

#[test]
fn a_value_without_a_parameter_name_takes_no_name() {
    let variant = |args: &str| {
        let body = format!(
            "let s = E::V({args}); print(match s {{ E::V(p, q) => p * 10 + q, _ => 0, }});"
        );
        format!("enum E {{ V(i64, i64), N }}\n{}", main_of(&body))
    };
    gives("variant_unnamed", &variant("1, 2"), &[], "12");
    refused(
        "variant_named",
        &variant("b=1, a=2"),
        &[],
        "E1107",
        "`E::V`",
    );
    let map = |args: &str| {
        main_of(&format!(
            "let mut m: map<i64, i64> = {{}}; m.insert({args}); print(m.get(1));"
        ))
    };
    gives("insert_unnamed", &map("1, 7"), &[], "7");
    refused(
        "insert_named",
        &map("value=7, key=1"),
        &[],
        "E1107",
        "`insert`",
    );
    let push = |args: &str| {
        let body = format!(
            "let v: Vec<i64> = vec_new(); let w: Vec<i64> = vec_push({args}); print(vec_len(w));"
        );
        format!("import std.vec;\n{}", main_of(&body))
    };
    gives("push_unnamed", &push("v, 5"), &[], "1");
    refused("push_named", &push("x=5, v=v"), &[], "E1107", "`x`");
}

#[test]
fn one_list_of_names_declares_a_name_one_time() {
    let rows = [
        (
            "extern",
            "extern \"C\" { fn labs(x: i64) -> i64; }\nfn labs(x: i64) -> i64 { return 42; }\n",
            "print(labs(0 - 7));",
            "a function",
        ),
        (
            "two_functions",
            "fn f() -> i64 { return 1; }\nfn f() -> i64 { return 2; }\n",
            "print(f());",
            "line 1",
        ),
        (
            "two_aliases",
            "type T = i64;\ntype T = u8;\n",
            "let x: T = 300; print(x as i64);",
            "a type alias",
        ),
        (
            "parameters",
            "fn f(a: i64, a: i64) -> i64 { return a; }\n",
            "print(f(3, 4));",
            "two parameters",
        ),
        (
            "fields",
            "struct S { x: i64, x: i64 }\n",
            "print(1);",
            "two fields",
        ),
    ];
    for (row, head, body, said) in rows {
        let main = format!("{head}{}", main_of(body));
        refused(&format!("twice_{row}"), &main, &[], "E2720", said);
    }
    let apart = "struct a { x: i64 }\nfn b(a: i64, x: i64) -> i64 { return a + x; }\n";
    let body = "let x: i64 = 3; let x: i64 = 4; print(b(3, x));";
    let main = format!("{apart}{}", main_of(body));
    gives("lists_of_their_own", &main, &[], "7");
    // Two kinds have one name in this release, and each use says which one it means.
    let kinds = [
        (
            "struct_fn",
            "struct f { x: i64 }\nfn f(x: i64) -> i64 { return x * 2; }\n",
            "print(f(1));",
            "2",
        ),
        (
            "const_fn",
            "const f: i64 = 5;\nfn f() -> i64 { return 20; }\n",
            "print(f() + f);",
            "25",
        ),
        (
            "struct_enum",
            "struct S { x: i64 }\nenum S { A, B }\n",
            "print(S::B as i64);",
            "1",
        ),
        ("trait_main", "trait main { }\n", "print(3);", "3"),
    ];
    for (row, head, body, want) in kinds {
        let main = format!("{head}{}", main_of(body));
        gives(&format!("kinds_{row}"), &main, &[], want);
    }
}

#[test]
fn a_literal_is_no_name() {
    let rows = [
        (
            "parameter",
            "fn f(true: i64) -> i64 { return true as i64; }\n",
            "print(f(5));",
        ),
        ("let", "", "let true: i64 = 5; print(true as i64);"),
        (
            "constant",
            "const false: i64 = 9;\n",
            "print(false as i64);",
        ),
    ];
    for (row, head, body) in rows {
        let main = format!("{head}{}", main_of(body));
        refused(&format!("literal_{row}"), &main, &[], "E1007", "keyword");
    }
}

const TWO: &str = "enum R { Foo(i64), Zip }\nenum Q { Bar(i64), Zap }\nstruct S { r: R }\n";

#[test]
fn an_arm_names_a_variant_of_the_enum_of_the_value() {
    let rows = [
        ("let", "let r = R::Foo(3);", "r"),
        ("name", "let s = R::Foo(3); let r = s;", "r"),
        ("field", "let s = S { r: R::Foo(3) };", "s.r"),
    ];
    for (row, head, value) in rows {
        let with = |arm: &str| {
            let body = format!("{head} print(match {value} {{ {arm}(x) => x, _ => 0, }});");
            format!("{TWO}{}", main_of(&body))
        };
        gives(&format!("own_enum_{row}"), &with("Foo"), &[], "3");
        for (at, arm) in ["Bar", "Some"].into_iter().enumerate() {
            let said = format!("has no variant `{arm}`");
            let row = format!("other_enum_{row}_{at}");
            refused(&row, &with(arm), &[], "E2008", &said);
        }
    }
}

/// The faces of a call `NAME(4)` whose value has a method.
const FACES: [&str; 4] = [
    "print(NAME(4).unwrap_or(1));",
    "print((NAME(4)).unwrap_or(1));",
    "print(((NAME(4))).unwrap());",
    "let o = NAME(4); print(o.unwrap_or(1));",
];

#[test]
fn a_function_with_the_name_of_a_variant_is_what_a_call_of_it_means() {
    for (name, sum, made) in [
        ("Ok", "Option<i64>", "Option::Some(9)"),
        ("Err", "Option<i64>", "Option::Some(9)"),
        ("Ok", "Result<i64, i64>", "Result::Ok(9)"),
        ("Some", "Result<i64, i64>", "Result::Ok(9)"),
    ] {
        let function = format!("fn {name}(x: i64) -> {sum} {{ return {made}; }}\n");
        let other = format!("pub {function}");
        let hidden = format!("{function}pub fn z() -> i64 {{ return 1; }}\n");
        for (at, face) in FACES.iter().enumerate() {
            let body = main_of(&face.replace("NAME", name));
            let row = format!("{name}_{}_{at}", &sum[..6]);
            gives(
                &format!("own_{row}"),
                &format!("{function}{body}"),
                &[],
                "9",
            );
            let main = format!("import a;\n{body}");
            gives(&format!("import_{row}"), &main, &[("a", &other)], "9");
            if name != "Err" {
                // Without `pub` it is no function of this file, so the call builds the variant.
                gives(&format!("hidden_{row}"), &main, &[("a", &hidden)], "4");
            }
        }
    }
}

#[test]
fn a_function_with_the_name_of_a_variant_has_the_methods_of_its_result_only() {
    let rows = [
        ("Ok", "i64", "x", "unwrap_or(1)"),
        ("Some", "i64", "x", "unwrap_or(1)"),
        ("Ok", "Option<i64>", "Option::Some(9)", "is_ok()"),
        ("Err", "Option<i64>", "Option::Some(9)", "is_err()"),
        ("Some", "Result<i64, i64>", "Result::Ok(9)", "is_some()"),
    ];
    for (at, (name, result, made, method)) in rows.into_iter().enumerate() {
        let function = format!("fn {name}(x: i64) -> {result} {{ return {made}; }}\n");
        let said = format!("the function `{name}`");
        for (face, call) in [format!("{name}(4)"), format!("({name}(4))")]
            .iter()
            .enumerate()
        {
            let body = main_of(&format!("let r = {call}.{method}; print(1);"));
            let row = format!("no_method_{at}_{face}");
            refused(&row, &format!("{function}{body}"), &[], "E2003", &said);
            let other = format!("pub {function}");
            let main = format!("import a;\n{body}");
            refused(
                &format!("{row}_import"),
                &main,
                &[("a", &other)],
                "E2003",
                &said,
            );
        }
    }
}

#[test]
fn a_name_of_the_program_is_none_that_the_compiler_makes() {
    for name in ["c", "__mind_arm_b"] {
        let body = format!(
            "let b: i64 = 3; let {name}: i64 = 4; let v: i64 = 5; \
             print(match v {{ b if b > 9 => 1, _ => b * 10 + {name}, }});"
        );
        gives(&format!("made_{name}"), &main_of(&body), &[], "34");
    }
}

/// The call names the innermost binding, also where a function of the file has the name.
#[test]
fn a_call_of_a_name_that_a_value_has_is_named() {
    let head = "fn a(x: i64) -> i64 { return x * 10; }\n";
    let param = format!("{head}fn f(a: i64) -> i64 {{ return a(2) + a; }}\n");
    let rows = [
        (
            "let",
            head,
            "let a: i64 = 6; let r: i64 = a(2); print(r + a);",
            "26",
        ),
        (
            "condition",
            head,
            "let a: i64 = 6; if a(2) > 5 { print(1); }",
            "1",
        ),
        ("parameter", param.as_str(), "print(f(1));", "21"),
    ];
    for (row, head, body, want) in rows {
        let main = format!("{head}{}", main_of(body));
        let row = format!("hidden_{row}");
        gives(&row, &main, &[], want);
        warned(
            &row,
            &main,
            &[],
            "hidden_call",
            "this calls the function `a`",
        );
    }
    let rows = [
        ("own_value", "let a: i64 = a(2); print(a);", "20"),
        (
            "inner",
            "if true { let a: i64 = 6; print(a); } print(a(2));",
            "6 20",
        ),
        (
            "closure",
            "let k: i64 = 1; let a = |k; x: i64| -> i64 { x + k }; print(a(2));",
            "3",
        ),
    ];
    for (row, body, want) in rows {
        let main = format!("{head}{}", main_of(body));
        gives(&format!("called_{row}"), &main, &[], want);
        warned(&format!("called_{row}"), &main, &[], "", "");
    }
}

/// A list without a written type beside a struct of the file with the name of its record.
#[test]
fn a_method_of_a_list_is_not_the_one_of_an_own_struct() {
    let own = |of: &str| {
        format!(
            "struct {of} {{ n: i64 }}\ntrait P {{ fn get(p: {of}, i: i64) -> i64; }}\n\
             impl P for {of} {{ fn get(p: {of}, i: i64) -> i64 {{ return 77; }} }}\n"
        )
    };
    let rows = [
        (
            "new",
            "Vec",
            "let mut r = array<i64>.new(); r.push(7); print(r.get(0));",
            "7",
        ),
        (
            "typed",
            "Vec",
            "let mut r: array<i64> = array<i64>.new(); r.push(7); print(r.get(0));",
            "7",
        ),
        (
            "pushed",
            "Vec",
            "let mut r = vec_new(); r = vec_push(r, 7); print(r.get(0));",
            "7",
        ),
        (
            "map",
            "Map",
            "let mut m = map_new(); m = map_insert(m, 4, 9); print(m.get(4));",
            "9",
        ),
        (
            "own_list",
            "Vec",
            "let v = Vec { n: 3 }; print(v.get(0));",
            "77",
        ),
        (
            "own_map",
            "Map",
            "let v = Map { n: 3 }; print(v.get(0));",
            "77",
        ),
    ];
    for (row, of, body, want) in rows {
        let main = format!("{}{}", own(of), main_of(body));
        gives(&format!("std_method_{row}"), &main, &[], want);
    }
}
