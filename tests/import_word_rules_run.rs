// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which module a written word means, and which function may answer a name, on both engines. The
//! order of the import lines never decides.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports" --test
//!        import_word_rules_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{
    Modules, assert_both, assert_build, assert_refused, check, eval_passes,
};

/// `body` is the body of `score`; the two import lines are written in both orders.
fn both_orders(stem: &str, lines: [&str; 2], body: &str, modules: Modules, expected: i64) {
    let [first, second] = lines;
    for (order, head) in [
        ("ab", format!("{first}\n{second}\n")),
        ("ba", format!("{second}\n{first}\n")),
    ] {
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        assert_both(&format!("{stem}_{order}"), &main, modules, expected);
    }
}

/// Both functions of one name are called, so a build stops at the link: the check accepts the
/// program and `mindc test` gives the value.
fn both_orders_unlinked(stem: &str, lines: [&str; 2], body: &str, modules: Modules, expected: i64) {
    let [first, second] = lines;
    for (order, head) in [
        ("ab", format!("{first}\n{second}\n")),
        ("ba", format!("{second}\n{first}\n")),
    ] {
        let stem = format!("{stem}_{order}");
        let main = format!("{head}fn score() -> i64 {{ {body} }}");
        let (code, log) = check(&stem, &main, modules);
        assert_eq!(code, 0, "{stem}: check\n{log}");
        let (passed, log) = eval_passes(&stem, &main, modules, expected);
        assert!(passed, "{stem}: mindc test must give {expected}:\n{log}");
        let (passed, log) = eval_passes(&stem, &main, modules, expected + 1);
        assert!(!passed, "{stem}: a wrong score must fail:\n{log}");
    }
}

#[test]
fn a_renamed_import_is_still_read_by_its_old_last_word() {
    let codec = ("a/codec", "pub fn f() -> i64 { return 9; }\n");
    let main = "import a.codec as c;\nfn score() -> i64 { return codec.f() * 10 + c.f(); }";
    assert_both("old_word", main, &[codec], 99);
}

#[test]
fn a_renamed_import_holds_its_new_name_first() {
    let left: Modules = &[
        (
            "codec",
            "pub fn codec_tag(x: i64) -> i64 { return x + 200; }\n",
        ),
        (
            "left",
            "pub fn codec_tag(x: i64) -> i64 { return x + 100; }\n",
        ),
    ];
    both_orders(
        "new_name",
        ["import left as codec;", "import codec as new_codec;"],
        "return codec.codec_tag(1);",
        left,
        101,
    );
    let swapped: Modules = &[
        ("a", "pub fn codec_tag(x: i64) -> i64 { return 1; }\n"),
        ("b", "pub fn codec_tag(x: i64) -> i64 { return 2; }\n"),
    ];
    let lines = ["import a as b;", "import b as a;"];
    both_orders("swapped_a", lines, "return a.codec_tag(0);", swapped, 2);
    both_orders("swapped_b", lines, "return b.codec_tag(0);", swapped, 1);
    let body = "return a.codec_tag(0) * 10 + b.codec_tag(0);";
    both_orders_unlinked("swapped", lines, body, swapped, 21);
}

#[test]
fn the_import_whose_whole_path_is_the_word_means_it() {
    let text = (
        "bignum_text",
        "pub fn big_digit(v: i64, b: i64) -> i64 { return 300 + v; }\n",
    );
    both_orders(
        "whole_std",
        ["import std.bignum_text;", "import bignum_text;"],
        "return bignum_text.big_digit(55, 10) - 300;",
        &[text],
        55,
    );
    let detmath = (
        "detmath",
        "pub fn pow(x: f64, y: f64) -> f64 { return 300.0; }\n",
    );
    both_orders(
        "whole_detmath",
        ["import std.detmath;", "import detmath;"],
        "return detmath.pow(2.0, 3.0) as i64 - 245;",
        &[detmath],
        55,
    );
    let string = (
        "string",
        "pub fn string_push_capacity(x: i64, y: i64) -> i64 { return x * 100 + y; }\n",
    );
    both_orders(
        "whole_string",
        ["import std.string;", "import string;"],
        "return string.string_push_capacity(3, 4) - 250;",
        &[string],
        54,
    );
    let plain: Modules = &[
        ("a/b", "pub fn codec_tag(x: i64) -> i64 { return 1; }\n"),
        ("b", "pub fn codec_tag(x: i64) -> i64 { return 2; }\n"),
    ];
    let lines = ["import a.b;", "import b;"];
    both_orders("whole_long", lines, "return a.b.codec_tag(0);", plain, 1);
    both_orders("whole_short", lines, "return b.codec_tag(0);", plain, 2);
    let body = "return b.codec_tag(0) * 10 + a.b.codec_tag(0);";
    both_orders_unlinked("whole_plain", lines, body, plain, 21);
}

/// What a module imports for itself does not make it declare a name.
#[test]
fn without_a_whole_path_the_only_module_that_declares_the_member_is_meant() {
    let std_only = (
        "x/util",
        "import std.bignum_text;\npub fn h() -> i64 { return 1; }\n",
    );
    let digit = (
        "y/util",
        "pub fn big_digit(v: i64, b: i64) -> i64 { return 300 + v; }\n",
    );
    both_orders(
        "one_of_two",
        ["import x.util;", "import y.util;"],
        "return util.big_digit(55, 10) - 300;",
        &[std_only, digit],
        55,
    );
    let other = ("z", "pub fn codec_tag(x: i64) -> i64 { return x + 700; }\n");
    let gives = (
        "y/util",
        "pub fn codec_tag(x: i64) -> i64 { return x + 200; }\n",
    );
    let lines = ["import x.util;", "import y.util;"];
    let body = "return util.codec_tag(1);";
    let imports = ("x/util", "import z;\npub fn other() -> i64 { return 1; }\n");
    both_orders(
        "behind_one_of_two",
        lines,
        body,
        &[other, imports, gives],
        201,
    );
    // With a call of its own, `z` and `y/util` are both called.
    let calls = (
        "x/util",
        "import z;\npub fn other() -> i64 { return z.codec_tag(5); }\n",
    );
    both_orders_unlinked("behind_called", lines, body, &[other, calls, gives], 201);
    let own = (
        "a",
        "pub fn big_digit(c: i64, base: i64) -> i64 { return 300 + c; }\n",
    );
    both_orders(
        "crossed",
        ["import std.bignum_text as a;", "import a as bignum_text;"],
        "return bignum_text.big_digit(55, 10) - 300 + a.big_digit(55, 10) * 10;",
        &[own],
        125,
    );
}

/// A function without `pub`, also one behind a `pub import`, does not make the word name two
/// modules. It still answers where no module of the word gives the name out.
#[test]
fn a_private_function_behind_a_pub_import_does_not_count() {
    let kept = (
        "p",
        "fn pick_tag() -> i64 { return 40; }\npub fn h() -> i64 { return 1; }\n",
    );
    let passes = ("x/util", "pub import p;\n");
    let gives = ("y/util", "pub fn pick_tag() -> i64 { return 9; }\n");
    let modules: Modules = &[kept, passes, gives];
    both_orders(
        "kept_behind",
        ["import x.util;", "import y.util;"],
        "return util.pick_tag();",
        modules,
        9,
    );
    let own = (
        "x/util",
        "fn pick_tag() -> i64 { return 40; }\npub fn h() -> i64 { return 1; }\n",
    );
    let other = ("y/util", "pub fn g() -> i64 { return 9; }\n");
    both_orders(
        "kept_alone",
        ["import x.util;", "import y.util;"],
        "return util.pick_tag();",
        &[own, other],
        40,
    );
}

#[test]
fn a_word_of_two_modules_that_declare_the_member_is_refused() {
    let gives = "pub fn codec_tag() -> i64 { return 7; }\n";
    let both: Modules = &[("x/util", gives), ("y/util", gives)];
    let main = "import x.util;\nimport y.util;\nfn score() -> i64 { return util.codec_tag(); }";
    assert_refused("two_declare", main, both, &["E2002", "main.mind"]);
    let (passed, log) = eval_passes("two_declare", main, both, 7);
    assert!(!passed && log.contains("E2002"), "two_declare: test\n{log}");
    // The name that `as` gave stands before the last segment of a std import.
    let own = (
        "a",
        "pub fn big_digit(c: i64, base: i64) -> i64 { return 300 + c; }\n",
    );
    both_orders(
        "new_name_over_std",
        ["import std.bignum_text;", "import a as bignum_text;"],
        "return bignum_text.big_digit(55, 10) - 300;",
        &[own],
        55,
    );
}

const PRIVATE_LEN: &str =
    "fn vec_len(n: i64) -> i64 { return 40; }\npub fn h() -> i64 { return 1; }\n";
const TWO: (&str, &str) = ("mid", "pub fn two(v: i64) -> i64 { return vec_len(v); }\n");

/// `score` calls `read` with a vector of two elements.
fn of_two(head: &str, read: &str) -> String {
    format!(
        "{head}\nfn score() -> i64 {{\n    let mut v: Vec<i64> = vec_new();\n    \
         v = vec_push(v, 5);\n    v = vec_push(v, 6);\n    return {read};\n}}"
    )
}

/// An `i64` can hold a handle, so the type of an argument does not decide against std.
#[test]
fn a_function_without_pub_does_not_answer_for_another_file() {
    let bare = of_two(
        "import side;\nfn count(v: i64) -> i64 { return vec_len(v); }",
        "count(v)",
    );
    assert_both("private_bare", &bare, &[("side", PRIVATE_LEN)], 2);
    let behind = of_two("import mid;\nimport side;", "mid.two(v)");
    assert_both("private_behind", &behind, &[TWO, ("side", PRIVATE_LEN)], 2);
}

#[test]
fn a_function_that_no_import_of_the_file_brings_does_not_stand_before_std() {
    let other = ("other", "import side;\npub fn k() -> i64 { return 1; }\n");
    let side = ("side", "pub fn vec_len(n: i64) -> i64 { return 40; }\n");
    let main = of_two("import mid;\nimport other;", "mid.two(v)");
    assert_both("unbrought", &main, &[TWO, other, side], 2);
}

const GIVEN_LEN: (&str, &str) = ("a", "pub fn vec_len(x: i64) -> i64 { return x; }\n");

/// A written number is no handle: such a call means the function that a file gives out, and a
/// name in the same project still means std.
#[test]
fn a_written_number_for_a_handle_means_the_function_that_another_file_gives() {
    // No import brings `a`, so only the build of the project reads it.
    let beside = "fn score() -> i64 { return vec_len(41); }";
    assert_build("written_beside", beside, &[GIVEN_LEN], 41);
    let mid = ("mid", "import a;\npub fn h() -> i64 { return 0; }\n");
    let main = of_two(
        "import mid;\nfn count(v: i64) -> i64 { return vec_len(v); }",
        "vec_len((40 + 1)) * 4 + vec_len(v) * 10 + count(v) + mid.h()",
    );
    assert_both("written_through", &main, &[mid, GIVEN_LEN], 186);
}

#[test]
fn a_function_that_the_export_list_leaves_out_does_not_answer() {
    let listed = (
        "a",
        "export { g }\npub fn is_dir_fd(x: i64) -> i64 { return 9; }\n\
         fn g() -> i64 { return 1; }\n",
    );
    let main = "import a;\nfn score() -> i64 { return is_dir_fd(0 - 1) + 20; }";
    assert_both("unlisted", main, &[listed], 20);
}

/// The value of a constant is lowered where it is read; its call stays the one of its file.
#[test]
fn a_constant_of_another_module_calls_the_function_of_its_file() {
    let main = "import rates;\nfn score() -> i64 { return rates.BASE; }";
    let constant = "export { BASE }\nconst BASE: i64 = string_len(20);\n";
    let own = format!("{constant}fn string_len(x: i64) -> i64 {{ let y = x * 2; return y; }}\n");
    assert_both("constant_own_call", main, &[("rates", &own)], 40);
    // The function of std reads the number as an address.
    assert_refused(
        "constant_std_call",
        main,
        &[("rates", constant)],
        &["E2001"],
    );
}

/// Two sources end in the word, so one of them is the import in full and the other is not.
#[test]
fn a_module_with_the_last_name_of_another_one_is_told_from_it() {
    let gives = |n: i64| format!("pub fn f() -> i64 {{ return {n}; }}\n");
    let (whole, nested) = (gives(2), gives(1));
    let modules: Modules = &[("b", &whole), ("a/b", &nested)];
    let lines = ["import a.b;", "import b;"];
    both_orders("last_name", lines, "return b.f();", modules, 2);
    both_orders("last_name_nested", lines, "return a.b.f();", modules, 1);
    let renamed = ["import a.b as c;", "import b;"];
    both_orders("last_name_as", renamed, "return b.f();", modules, 2);
    both_orders("last_name_as_new", renamed, "return c.f();", modules, 1);
}

/// A function of the file has no members: it takes no word from an import, also not from one
/// that `as` renames. A type or a value of the word does, and the call is refused.
#[test]
fn a_function_of_the_file_takes_no_word_and_a_type_or_a_value_does() {
    let codec = ("a/codec", "pub fn f() -> i64 { return 9; }\n");
    let file = |declared: &str| {
        format!("import a.codec as c;\n{declared}\nfn score() -> i64 {{ return codec.f(); }}")
    };
    let function = file("fn codec() -> i64 { return 1; }");
    assert_both("beside_fn", &function, &[codec], 9);
    let own_method = "struct codec { a: i64 }\ntrait T { fn f(self) -> i64; }\n\
                      impl T for codec { fn f(self) -> i64 { return 1; } }";
    for (stem, declared) in [
        ("beside_struct", "struct codec { a: i64 }"),
        ("beside_const", "const codec: i64 = 3;"),
        ("beside_method", own_method),
    ] {
        let main = file(declared);
        assert_refused(stem, &main, &[codec], &["E2002", "main.mind"]);
        let (passed, log) = eval_passes(stem, &main, &[codec], 9);
        assert!(!passed && log.contains("E2002"), "{stem}: test\n{log}");
    }
}

/// `mindc test` reads the module of the word also for a name that the runtime has. The build of
/// these stops at the link, so only the test is asked.
#[test]
fn a_word_decides_the_call_of_a_runtime_name_in_mindc_test() {
    let is = |add: &str| format!("pub fn is_dir_fd(x: i64) -> i64 {{ return x + {add}; }}\n");
    let (one, two) = (is("1"), is("2"));
    let (left, codec, far) = (is("100"), is("200"), is("700"));
    let reads = "import z;\npub fn other() -> i64 { return z.is_dir_fd(5); }\n";
    let cases: [(&str, &str, &str, Modules, i64); 4] = [
        (
            "swapped",
            "import a as b;\nimport b as a;",
            "a.is_dir_fd(0) * 10 + b.is_dir_fd(0)",
            &[("a", &one), ("b", &two)],
            21,
        ),
        (
            "new_name",
            "import codec as new_codec;\nimport left as codec;",
            "codec.is_dir_fd(1)",
            &[("left", &left), ("codec", &codec)],
            101,
        ),
        (
            "declarer",
            "import x.util;\nimport y.util;",
            "util.is_dir_fd(1)",
            &[("z", &far), ("x/util", reads), ("y/util", &codec)],
            201,
        ),
        (
            "whole",
            "import a.b;\nimport b;",
            "b.is_dir_fd(0) * 10 + a.b.is_dir_fd(0)",
            &[("a/b", &one), ("b", &two)],
            21,
        ),
    ];
    for (stem, head, read, modules, expected) in cases {
        let stem = format!("runtime_{stem}");
        let main = format!("{head}\nfn score() -> i64 {{ return {read}; }}");
        let (passed, log) = eval_passes(&stem, &main, modules, expected);
        assert!(passed, "{stem}: mindc test must give {expected}:\n{log}");
        let (passed, log) = eval_passes(&stem, &main, modules, expected + 1);
        assert!(!passed, "{stem}: a wrong score must fail:\n{log}");
    }
}
