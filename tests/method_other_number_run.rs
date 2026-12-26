// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method call that gives another number of values than the method of std takes, beside a
//! function of the program that takes this number. Release 0.10.6 called the function of the
//! program. The build does so where it knows the type of the value before the lowering; here only
//! the lowering knows it, or the function is in another file, and the build says so: the function
//! of the runtime would read a value that nobody gave, or leave one out, without a word.
#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_build, assert_refused, printed_with};

type Modules = &'static [(&'static str, &'static str)];

/// Name, `main` with `CALL` where the method call stands, the other files, the method call, the
/// call of the function by its name, and the value that release 0.10.6 gave for both.
type Row = (
    &'static str,
    &'static str,
    Modules,
    &'static str,
    &'static str,
    i64,
);

const SLICE: &str = "fn string_slice(s: string, a: i64) -> i64 { return 40 + a; }\n";

const ROWS: &[Row] = &[
    (
        "on_the_result_of_trim",
        "fn string_slice(s: string, a: i64) -> i64 { return 40 + a; }\n\
         fn score() -> i64 {\n    let s: string = \" hello \";\n    let t = s.trim();\n    \
         return CALL;\n}\n",
        &[],
        "t.slice(2)",
        "string_slice(t, 2)",
        42,
    ),
    (
        "on_the_parts_of_a_text",
        "fn string_slice(s: string, a: i64) -> i64 { return 40 + a; }\n\
         fn score() -> i64 {\n    let s: string = \"a,bb,c\";\n    let mut t: i64 = 0;\n    \
         for p in s.split(\",\") { t = t + CALL; }\n    return t;\n}\n",
        &[],
        "p.slice(1)",
        "string_slice(p, 1)",
        123,
    ),
    (
        "on_the_bytes_of_a_text",
        "fn vec_get(v: array<i64>, i: i64, d: i64) -> i64 { return d + 1; }\n\
         fn score() -> i64 {\n    let s: string = \"hello\";\n    let b = s.to_utf8_bytes();\n    \
         return CALL;\n}\n",
        &[],
        "b.get(9, 40)",
        "vec_get(b, 9, 40)",
        41,
    ),
    (
        "on_a_slice",
        "fn vec_get(v: [i64], i: i64, d: i64) -> i64 { return d + 1; }\n\
         fn first(v: [i64]) -> i64 { return CALL; }\n\
         fn score() -> i64 { let v: array<i64> = [1, 2]; return first(v); }\n",
        &[],
        "v.get(7, 3)",
        "vec_get(v, 7, 3)",
        4,
    ),
    (
        "a_function_that_only_the_runtime_has",
        "fn vec_pop(v: array<i64>, n: i64) -> i64 { return n * 2; }\n\
         fn score() -> i64 { let v: array<i64> = [1, 2, 3]; let r: i64 = CALL; return r; }\n",
        &[],
        "v.pop(4)",
        "vec_pop(v, 4)",
        8,
    ),
    (
        "a_function_of_an_import",
        "use util\nfn score() -> i64 { let s: string = \"hello\"; return CALL; }\n",
        &[(
            "util",
            "pub fn string_slice(s: string, a: i64) -> i64 {\n    return 40 + a;\n}\n",
        )],
        "s.slice(2)",
        "util.string_slice(s, 2)",
        42,
    ),
];

/// No value of the runtime in the place of the value of the program: a refusal with the place.
#[test]
fn the_method_call_is_refused() {
    for (case, main, modules, method, _, _) in ROWS {
        let main = main.replace("CALL", method);
        assert_refused(
            case,
            &main,
            modules,
            &["gives another number of values", "by its name"],
        );
    }
}

/// The type of a map is known before the lowering, so its method is the function of the program.
#[test]
fn a_method_of_a_map_with_another_number_is_the_own_function() {
    for (case, call) in [("keys", "m.keys(3)"), ("keys_by_name", "map_keys(m, 3)")] {
        let main = format!(
            "fn map_keys(m: map<i64, i64>, n: i64) -> i64 {{ return n + 1; }}\n\
             fn score() -> i64 {{\n    let mut m: map<i64, i64> = {{}};\n    m.insert(1, 2);\n    \
             return {call};\n}}\n"
        );
        assert_build(&format!("own_{case}_of_a_map"), &main, &[], 4);
    }
}

/// The control: what the refusal tells the user to write builds, with the value of 0.10.6.
#[test]
fn the_call_by_name_gives_the_value() {
    for (case, main, modules, _, by_name, want) in ROWS {
        let main = main.replace("CALL", by_name);
        assert_build(&format!("{case}_by_name"), &main, modules, *want);
    }
}

/// The call on the name of the type, beside a function without `pub` of another file that takes
/// this number: this file does not see it, and the function of std takes another number.
#[test]
fn a_call_on_the_type_name_is_counted_with_the_values_of_std() {
    let main = |call: &str| {
        format!(
            "use util\nfn score() -> i64 {{\n    let s: string = \"hello\";\n    \
             let n: i64 = {call};\n    return n + go();\n}}\n"
        )
    };
    let go = "pub fn go() -> i64 { return 100; }\n";
    let len = format!("fn string_len(s: string, a: i64) -> i64 {{ return 40 + a; }}\n{go}");
    let slice = format!("{SLICE}{go}");
    for (case, call, util, std) in [
        ("len_on_the_type", "String.len(s, 2)", &len, 1),
        ("slice_on_the_type", "String.slice(s, 2)", &slice, 3),
        ("len_on_the_small_name", "string.len(s, 2)", &len, 1),
    ] {
        let wanted = format!("expects {std} argument(s); got 2");
        assert_refused(case, &main(call), &[("util", util)], &[&wanted]);
    }
    let of_std = main("String.len(s)");
    assert_build("len_on_the_type_of_std", &of_std, &[("util", &len)], 105);
}

/// The control: with the number of values of std the method is the one of std, as before.
#[test]
fn the_number_of_std_means_std() {
    let main = format!(
        "{SLICE}fn score() -> i64 {{\n    let s: string = \" hello \";\n    let t = s.trim();\n    \
         let u: string = t.slice(1, 3);\n    \
         return u.len() + t.get_byte(0);\n}}\n"
    );
    assert_build("number_of_std", &main, &[], 106);
}

/// Where the call means the function of the program, its value is what that function declares, not
/// what the function of std gives: a number is printed and compared as a number, a text as a text.
// Mutant: `own_of_other_number` answers `None`.
#[test]
fn the_value_is_the_one_of_the_own_function() {
    let own = [
        SLICE,
        "fn string_len(s: string, n: i64) -> string { return \"xy\"; }\n",
        "fn vec_get(v: array<string>, i: i64, d: i64) -> i64 { return d + 1; }\n",
    ]
    .concat();
    let with = |body: &str| {
        format!("{own}fn score() -> i64 {{\n    let s: string = \"abc\";\n    {body}\n}}\n")
    };
    for (case, body, want) in [
        (
            "with_itself",
            "if s.slice(2) == s.slice(2) { return 7; } return 1;",
            7,
        ),
        (
            "with_a_name",
            "let n: i64 = 42; if s.slice(2) == n { return 7; } return 1;",
            7,
        ),
        (
            "two_names",
            "let x = s.slice(2); let y = s.slice(1); if x == y { return 1; } return y - 34;",
            7,
        ),
        ("a_text", "if s.len(2) == \"xy\" { return 7; } return 1;", 7),
    ] {
        assert_both(case, &with(body), &[], want);
    }
    for (case, body, want) in [
        ("print_a_number", "print(s.slice(2)); return 1;", "42"),
        (
            "print_a_name",
            "let x = s.slice(2); print(x); return 1;",
            "42",
        ),
        ("print_a_text", "print(s.len(2)); return 1;", "xy"),
        (
            "print_of_a_list_of_texts",
            "let v: array<string> = [\"a\", \"b\"]; print(v.get(0, 4)); return 1;",
            "5",
        ),
    ] {
        if let Some(text) = printed_with(case, &with(body), &[]) {
            assert_eq!(text.trim_end(), want, "{case}");
        }
    }
}

/// A value goes to the place of the function of the program, and a list that it gives has its own
/// elements.
#[test]
fn the_values_go_to_the_own_function() {
    let text = "fn string_slice(s: string, t: string) -> string { return t; }\n\
                fn score() -> i64 {\n    let s: string = \"abc\";\n    \
                if s.slice(\"x\") == \"x\" { return 7; }\n    return 1;\n}\n";
    assert_both("a_text_for_a_number_of_std", text, &[], 7);
    let list = "fn string_split(s: string, t: string, n: i64) -> array<i64> { return [n, 20]; }\n\
                fn score() -> i64 {\n    let s: string = \"a,b\";\n    let mut t: i64 = 0;\n    \
                for p in s.split(\",\", 3) { t = t + p; }\n    return t;\n}\n";
    assert_both("numbers_for_texts_of_std", list, &[], 23);
}

/// The same for a function that std does not write, as the runtime has it alone.
// Mutant: the typer asks for the functions that std writes only.
#[test]
fn a_method_of_the_runtime_with_another_number_means_the_own_function() {
    let text = "let s: string = \"a,b\"; ";
    for (stem, own, body) in [
        (
            "split_number",
            "string_split(s: string, t: string, n: i64) -> i64 { return n + 20; }",
            "return s.split(\",\", 3);",
        ),
        (
            "split_none",
            "string_split(s: string) -> i64 { return 23; }",
            "return s.split();",
        ),
        (
            "split_text",
            "string_split(s: string, t: string, n: i64) -> string { return \"xyz\"; }",
            "let r = s.split(\",\", 3); return r.len() + 20;",
        ),
        (
            "split_list",
            "string_split(s: string, t: string, n: i64) -> array<i64> { return [n, 20]; }",
            "let v = s.split(\",\", 3); return v[0] + v[1];",
        ),
        (
            "trim_number",
            "string_trim(s: string, n: i64) -> i64 { return n + 20; }",
            "return s.trim(3);",
        ),
        (
            "to_bytes",
            "string_to_utf8_bytes(s: string, n: i64) -> i64 { return n + 20; }",
            "return s.to_utf8_bytes(3);",
        ),
        (
            "from_bytes",
            "string_from_utf8_bytes(s: string, n: i64) -> i64 { return n + 20; }",
            "return s.from_utf8_bytes(3);",
        ),
    ] {
        let main = format!("fn {own}\nfn score() -> i64 {{ {text}{body} }}\n");
        assert_both(&format!("of_the_runtime_{stem}"), &main, &[], 23);
    }
}

/// The first parameter of the own function may have an alias of the text as its type.
// Mutant: `takes` asks the written name and not the alias.
#[test]
fn an_alias_of_the_text_is_a_text() {
    let own = "type Txt = string;\nfn string_slice(s: Txt, n: i64) -> i64 { return n + 5; }\n\
               fn string_len(s: Txt, n: i64) -> i64 { return n + 6; }\n";
    for (stem, body, expected) in [
        ("returned", "return s.slice(2);", 7),
        ("compared", "if s.slice(2) == 7 { return 7; } return 1;", 7),
        (
            "equal",
            "if s.slice(2) == s.slice(2) { return 7; } return 1;",
            7,
        ),
        ("length", "return s.len(2) + s.len();", 11),
    ] {
        let main = format!("{own}fn score() -> i64 {{ let s: string = \"abc\"; {body} }}\n");
        assert_both(&format!("alias_{stem}"), &main, &[], expected);
    }
}
