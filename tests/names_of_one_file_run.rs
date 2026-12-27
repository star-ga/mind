// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name means in one file: an argument that is written with a name, a second declaration
//! of a name, a literal as a name, a variant of another enum in a pattern, a function with the
//! name of a variant, and a name that looks like one of the compiler.
//!
//! Mutants, each one turns its test red: `misnamed` that finds nothing; `twice::allowed` that
//! allows each pair; `twice::keyword` without `true`; `bare_patterns::other_enum` that gives
//! `None`; `own_variant` without `Err`; the arm name of `match_names::set_apart` without its mark.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused};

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

/// The names of the arguments are those of the function that the call reaches. Catches: a function
/// of the program judged by one of std, a call with a module judged by a closure or a function
/// here, a call in front of a closure judged by the closure, and a function inside a function
/// judged by one of the file.
#[test]
fn a_call_asks_for_the_names_of_the_function_that_it_reaches() {
    let taken = |a: &str, b: &str| format!("the argument named `{a}` stands where `{b}` is taken");
    let both = |row: &str, main: &str, files: Files, (right, wrong): (&str, &str), want: &str| {
        let said = taken("b", "a");
        gives(
            &format!("reaches_{row}"),
            &main.replace("ARGS", right),
            files,
            want,
        );
        let main = main.replace("ARGS", wrong);
        refused(
            &format!("reaches_{row}_swapped"),
            &main,
            files,
            "E1107",
            &said,
        );
    };
    let ab = ("a=1, b=2", "b=2, a=1");
    for name in ["string_len", "vec_push", "map_get", "string_push_byte"] {
        let own = format!("fn {name}(a: i64, b: i64) -> i64 {{ return a * 10 + b; }}\n");
        let call = main_of(&format!("print({name}(ARGS));"));
        both(name, &format!("{own}{call}"), &[], ab, "12");
        let block = format!("module m {{ {} }}\n{call}", own.trim_end());
        both(&format!("block_{name}"), &block, &[], ab, "12");
        let inner = main_of(&format!("{} print({name}(ARGS));", own.trim_end()));
        both(&format!("inner_{name}"), &inner, &[], ab, "12");
    }
    let import = "import other;\n";
    let closure = "let k: i64 = 2; let f = |k; x: i64| -> i64 { x * k };";
    let beside = format!(
        "{import}{}",
        main_of(&format!("{closure} print(f(x=4)); print(other.f(ARGS));"))
    );
    both("qualified_closure", &beside, OTHER, ab, "8 12");
    let x_y = "fn f(x: i64, y: i64) -> i64 { return x * 100 + y; }\n";
    let beside = format!(
        "{import}{x_y}{}",
        main_of("print(other.f(ARGS)); print(f(x=1, y=2));")
    );
    both("qualified_function", &beside, OTHER, ab, "12 102");
    let behind = format!(
        "{F}{}",
        main_of(&format!("print(f(ARGS)); {closure} print(f(x=4));"))
    );
    both("closure_behind", &behind, &[], ab, "12 8");
    let other = format!(
        "fn g() -> i64 {{ {} return f(x=1, y=2); }}\n",
        x_y.trim_end()
    );
    let both_names = format!("{F}{other}{}", main_of("print(f(ARGS)); print(g());"));
    both("inner_beside", &both_names, &[], ab, "12 102");
    let local = format!("{F}{}", main_of("let f: i64 = 3; print(f(ARGS) + f - 3);"));
    both("local_of_the_name", &local, &[], ab, "12");
    // A method of a type of another file is not known here, so the call is taken by its places.
    let lib: Files = &[(
        "other",
        "pub struct P { v: i64 }\npub trait T { fn sub(self: P, x: i64, y: i64) -> i64; }\nimpl T for P { fn sub(self: P, x: i64, y: i64) -> i64 { return self.v + x - y; } }\npub fn mk(v: i64) -> P { return P { v: v }; }\n",
    )];
    let body = main_of("let p = other.mk(5); print(p.sub(x = 2, y = 1));");
    gives(
        "reaches_imported_method",
        &format!("{import}{body}"),
        lib,
        "6",
    );
    // A comment in front of a value is no name of it.
    let noted =
        main_of("print(f(\n // b =\n 5, /* a = */ 2)); print(string_len(\n // text =\n \"ab\"));");
    gives("reaches_comment", &format!("{F}{noted}"), &[], "52 2");
    let noted = format!(
        "enum E {{ V(i64), N }}\n{}",
        main_of("let e = E::V(\n // a =\n 4); match e { E::V(x) => print(x), E::N => print(0), }")
    );
    gives("reaches_comment_variant", &noted, &[], "4");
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
            "struct_fn",
            "struct f { x: i64 }\nfn f(x: i64) -> i64 { return x * 2; }\n",
            "print(f(1));",
            "a struct",
        ),
        (
            "const_fn",
            "const f: i64 = 5;\nfn f() -> i64 { return 20; }\n",
            "print(f() + f);",
            "a constant",
        ),
        (
            "struct_enum",
            "struct S { x: i64 }\nenum S { A, B }\n",
            "print(S::B as i64);",
            "an enum",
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

#[test]
fn a_function_with_the_name_of_a_variant_is_not_taken_for_it() {
    for name in ["Ok", "Err"] {
        let head = format!(
            "fn {name}(x: i64) -> Option<i64> {{ return if x > 1 {{ Some(x + 5) }} else {{ None }}; }}\n"
        );
        let main = format!(
            "{head}{}",
            main_of(&format!("print({name}(4).unwrap_or(1));"))
        );
        let said = format!("the function `{name}`");
        refused(&format!("own_{name}"), &main, &[], "E2003", &said);
        let body = format!("let o: Option<i64> = {name}(4); print(o.unwrap_or(1));");
        let main = format!("{head}{}", main_of(&body));
        gives(&format!("own_{name}_let"), &main, &[], "9");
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
