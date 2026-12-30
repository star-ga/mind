// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function with the name `Some`, `Ok` or `Err`, and a method behind a call of it: the call is
//! the function of the file or the `pub` one of an import, and its result has the method or the
//! program is refused. A function of a file that this one does not import has no say: the call is
//! the variant of the language.
//!
//! Mutants, each one turns its test red: `own_variant::check` that returns at once; `of_variant`
//! without `function`; `hides_private` without the variants; `keep_variant` that returns at once,
//! that takes an import of an item for one of the module, or that forgets what a module gives on.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{gives, refused, tested};

/// A function `main` with this body, which returns 0.
fn main_of(body: &str) -> String {
    format!("fn main() -> i64 {{ {body} return 0; }}\n")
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

/// Functions with the names of the variants, in a file `b` that also gives `z`.
fn of_variants(result: &str, made: &str) -> String {
    let one = |name| format!("pub fn {name}(x: i64) -> {result} {{ return {made}; }}\n");
    let all = ["Ok", "Err", "Some"].map(one).concat();
    format!("{all}pub fn z() -> i64 {{ return 1; }}\n")
}

/// The ways to see `b` without its functions: nobody imports it, only another import does, or an
/// import names another item of it.
const Y: &str = "pub fn y() -> i64 { return 1; }\n";
const APART: [(&str, &str, &str); 6] = [
    ("alone", "", Y),
    (
        "behind",
        "import a;\n",
        "import b;\npub fn y() -> i64 { return b.z(); }\n",
    ),
    ("item", "use b.z;\n", Y),
    ("passed_item", "import a;\n", "pub use b.z;\n"),
    ("item_beside_passed", "use a.y;\n", PASSES),
    ("item_of_passed", "use a.z;\n", PASSES),
];
const PASSES: &str = "pub import b;\npub fn y() -> i64 { return 1; }\n";
/// Its list gives on a function of an import without `pub`.
const LISTS: &str = "export { Ok, y }\nimport b;\npub fn y() -> i64 { return 1; }\n";

#[test]
fn a_function_of_a_file_that_is_not_imported_leaves_the_variant() {
    let more = [
        ("print((NAME(4)).unwrap());", "4"),
        (
            "let mut s: i64 = 0; for i in 0..3 { s = s + NAME(i).unwrap_or(1); } print(s);",
            "3",
        ),
        ("print(g().unwrap_or(1));", "4"),
        ("print(h(NAME(4)));", "4"),
    ];
    let b = of_variants("Option<i64>", "Option::Some(9)");
    for (way, import, a) in APART {
        let files = [("a", a), ("b", b.as_str())];
        for (name, sum) in [("Ok", "Result<i64, i64>"), ("Some", "Option<i64>")] {
            let own = format!(
                "{import}fn g() -> {sum} {{ return {name}(4); }}\n\
                 fn h(r: {sum}) -> i64 {{ return r.unwrap_or(1); }}\n"
            );
            let faces = FACES.iter().map(|face| (*face, "4")).chain(more);
            for (at, (face, want)) in faces.enumerate() {
                let main = format!("{own}{}", main_of(&face.replace("NAME", name)));
                gives(&format!("apart_{way}_{name}_{at}"), &main, &files, want);
            }
        }
        for (at, (body, want)) in [
            ("print(Err(4).unwrap_or(1));", "1"),
            ("let r = Err(4); print(r.unwrap_or(1));", "1"),
            ("if Ok(4).is_ok() { print(1); }", "1"),
            ("if Err(4).is_err() { print(1); }", "1"),
            ("if Some(4).is_some() { print(1); }", "1"),
            ("print(match Ok(4) { Ok(v) => v, Err(e) => 1 });", "4"),
        ]
        .into_iter()
        .enumerate()
        {
            let main = format!("{import}{}", main_of(body));
            gives(&format!("apart_{way}_more_{at}"), &main, &files, want);
        }
    }
}

#[test]
fn a_function_of_another_result_that_is_not_imported_refuses_nothing() {
    let number = of_variants("i64", "x");
    let in_c = "extern \"C\" { fn Ok(x: i64) -> i64; }\npub fn z() -> i64 { return 1; }\n";
    let main = main_of("print(Ok(4).unwrap_or(1)); if Ok(4).is_ok() { print(2); }");
    for (row, b) in [("number", number.as_str()), ("in_c", in_c)] {
        gives(&format!("apart_{row}"), &main, &[("b", b)], "4 2");
    }
    // A C function has no `pub`: an import of its file leaves the variant too.
    gives(
        "apart_in_c_import",
        &format!("import b;\n{main}"),
        &[("b", in_c)],
        "4 2",
    );
    // The import of the module takes the same call for the function, and so does one of the item.
    refused(
        "item_in_c",
        &format!("use b.Ok;\n{main}"),
        &[("b", in_c)],
        "E2003",
        "the function `Ok`",
    );
    refused(
        "with_import",
        &format!("import b;\n{main}"),
        &[("b", &number)],
        "E2003",
        "the function `Ok`",
    );
}

#[test]
fn each_file_asks_its_own_imports() {
    let b = of_variants("Option<i64>", "Option::Some(9)");
    let call = "pub fn q() -> i64 { return Ok(4).unwrap_or(1); }\n";
    let with = format!("import b;\n{call}");
    let main = main_of("print(a.q()); print(Ok(4).unwrap_or(1));");
    for (row, import, a, want) in [
        ("neither", "", call, "4 4"),
        ("the_import", "", with.as_str(), "9 4"),
        ("the_main_file", "import b;\n", call, "4 9"),
        ("both", "import b;\n", with.as_str(), "9 9"),
    ] {
        let main = format!("import a;\n{import}{main}");
        gives(&format!("asks_{row}"), &main, &[("a", a), ("b", &b)], want);
    }
}

#[test]
fn an_import_gives_the_function_in_each_form() {
    let b = of_variants("Option<i64>", "Option::Some(9)");
    let hidden = b.replace("pub fn Ok", "fn Ok");
    for (row, import, a, b) in [
        ("module", "import b;\n", Y, b.as_str()),
        ("alias", "import b as q;\n", Y, &b),
        ("item", "use b.Ok;\n", Y, &b),
        ("item_without_pub", "use b.Ok;\n", Y, &hidden),
        ("passed_on", "import a;\n", "pub import b;\n", &b),
        ("item_passed_on", "import a;\n", "pub use b.Ok;\n", &b),
        ("item_of_passed", "use a.Ok;\n", PASSES, &b),
        ("listed", "import a;\n", LISTS, &b),
    ] {
        for (at, face) in FACES.iter().enumerate() {
            let main = format!("{import}{}", main_of(&face.replace("NAME", "Ok")));
            gives(
                &format!("given_{row}_{at}"),
                &main,
                &[("a", a), ("b", b)],
                "9",
            );
        }
    }
}

#[test]
fn mindc_test_asks_the_imports_too() {
    let b = of_variants("Option<i64>", "Option::Some(9)");
    let of = |import: &str, want: i64| {
        let assert = format!("assert Ok(4).unwrap_or(1) == {want};");
        format!("{import}#[test]\nfn t() {{ {assert} }}\n")
    };
    for (way, import, a) in APART {
        let files = [("a", a), ("b", b.as_str())];
        tested(&format!("test_{way}"), &of(import, 4), &files, 1);
    }
    for (way, import, a) in [
        ("module", "import b;\n", Y),
        ("item", "use b.Ok;\n", Y),
        ("passed_on", "import a;\n", "pub import b;\n"),
    ] {
        let files = [("a", a), ("b", b.as_str())];
        tested(&format!("test_given_{way}"), &of(import, 9), &files, 1);
    }
}
