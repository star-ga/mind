// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which reads tell two files with one module name apart (`E2046`).
//!
//! A name counts when it is read behind a word that another import has too, behind a module that
//! passes it on, and in a project with a list of sources.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
#[path = "common/module_rows.rs"]
mod module_rows;
use module_rows::*;

const CODEC: (&str, &str) = ("app/src/net/codec.mind", ONE);
const FOREIGN: (&str, &str) = ("lib/src/codec.mind", TWO);
const BOTH: [&str; 2] = ["app/src/net/codec.mind", "lib/src/codec.mind"];

/// A module text with `imports` and a function of its own.
fn passes(imports: &[&str]) -> String {
    let lines: String = imports.iter().map(|i| format!("{i};\n")).collect();
    lines + "pub fn own() -> i64 {\n    return 0;\n}\n"
}

#[test]
fn a_word_of_two_imports_is_read_from_the_one_with_the_name() {
    // `std.math` has the word `math` too, and no `wrap_one`.
    let main = main_of(&["math", "std.math"], "math.wrap_one()");
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/math.mind", ONE),
        ("lib/src/math.mind", TWO),
    ];
    refused(&files, &["app/src/net/math.mind", "lib/src/math.mind"]);
    let main = main_of(&["net.math", "std.math"], "math.wrap_one()");
    files[0].1 = main.as_str();
    gives(&files, &[], 1);
    // A renamed import with the word: without the name, and with it.
    for util in [EXTRA, "pub fn wrap_one() -> i64 {\n    return 3;\n}\n"] {
        let main = main_of(&["codec", "util as codec"], "codec.wrap_one()");
        let files = [
            ("app/src/main.mind", main.as_str()),
            ("app/src/util.mind", util),
            CODEC,
            FOREIGN,
        ];
        refused(&files, &BOTH);
    }
}

#[test]
fn a_name_behind_a_module_that_passes_it_on_counts() {
    let one = passes(&["pub import codec"]);
    let far = passes(&["pub import b"]);
    let plain = passes(&["import codec"]);
    let deep = [
        ("app/src/a.mind", far.as_str()),
        ("app/src/b.mind", one.as_str()),
    ];
    let near = [("app/src/a.mind", one.as_str()), ("app/src/b.mind", EXTRA)];
    let quiet = [
        ("app/src/a.mind", plain.as_str()),
        ("app/src/b.mind", EXTRA),
    ];
    for (modules, import, value) in [
        (near, "a", "a.wrap_one()"),
        (near, "a as z", "z.wrap_one()"),
        (deep, "a", "a.wrap_one()"),
        (quiet, "a", "a.wrap_one()"),
        (deep, "a", "wrap_one()"),
    ] {
        let main = main_of(&[import], value);
        let main = ("app/src/main.mind", main.as_str());
        refused(&[main, modules[0], modules[1], CODEC, FOREIGN], &BOTH);
    }
    // Two folders of the project have the file name.
    let main = main_of(&["a"], "a.wrap_one()");
    let main = ("app/src/main.mind", main.as_str());
    let web = ("app/src/web/codec.mind", TWO);
    refused(&[main, near[0], CODEC, web], &[CODEC.0, web.0]);
    // The whole path says the file, and a module between them has the name itself.
    let whole = passes(&["pub import net.codec"]);
    let whole = ("app/src/a.mind", whole.as_str());
    gives(&[main, whole, CODEC, FOREIGN], &[], 1);
    let itself = "pub import codec;\npub fn wrap_one() -> i64 {\n    return 5;\n}\n";
    let main = main_of(&["a"], "a.wrap_one() + a.extra()");
    let itself = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", itself),
        CODEC,
        ("lib/src/codec.mind", EXTRA),
    ];
    gives(&itself, &[], 14);
    // The name comes through another module, and the dependency does not have it.
    let main = main_of(&["codec", "a"], "a.wrap_one() + extra()");
    let other = passes(&["pub import b"]);
    let other = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", other.as_str()),
        ("app/src/b.mind", TWO),
        CODEC,
        ("lib/src/codec.mind", EXTRA),
    ];
    gives(&other, &[], 11);
    // It comes from a module of std that is passed on beside the import.
    let main = main_of(&["a"], "a.big_digit(53, 10) + a.extra()");
    let passed = passes(&["pub import codec", "pub import std.bignum_text"]);
    let of_std = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", passed.as_str()),
        (
            CODEC.0,
            "pub fn big_digit(c: i64, base: i64) -> i64 {\n    return 1;\n}\n",
        ),
        ("lib/src/codec.mind", EXTRA),
    ];
    gives(&of_std, &[], 14);
}

#[test]
fn a_list_of_sources_has_the_rule_in_each_order() {
    let near = "pub struct P {\n    a: i64,\n    b: i64,\n}\n\npub fn make() -> P {\n    return P { a: 1, b: \
                2 };\n}\n";
    let far = "pub struct P {\n    b: i64,\n    a: i64,\n}\n\npub fn other() -> P {\n    return P { a: 3, b: \
               4 };\n}\n";
    let main = |import: &str| {
        format!(
            "import {import};\n\nfn go() -> i64 {{\n    let p: P = make();\n    return p.a;\n}}\n\n{}",
            main_of(&[], "go()")
        )
    };
    let (short, whole) = (main("codec"), main("src.net.codec"));
    let lists = [
        ["src/main.mind", "src/net/codec.mind", "src/web/codec.mind"],
        ["src/web/codec.mind", "src/net/codec.mind", "src/main.mind"],
    ];
    for list in lists {
        let manifest = listed(&list);
        let mut files = [
            ("app/src/main.mind", short.as_str()),
            ("app/src/net/codec.mind", near),
            ("app/src/web/codec.mind", far),
            ("app/Mind.toml", manifest.as_str()),
        ];
        let needles = [files[1].0, files[2].0, "`import src.net.codec;`"];
        refused(&files, &needles);
        files[0].1 = whole.as_str();
        gives(&files, &[], 1);
        // One name in both files, read behind a module that passes it on.
        let passed = passes(&["pub import codec"]);
        let all = [&list[..], &["src/a.mind"]].concat();
        let (manifest, main) = (listed(&all), main_of(&["src.a"], "a.wrap_one()"));
        let files = [
            ("app/src/main.mind", main.as_str()),
            ("app/src/a.mind", passed.as_str()),
            CODEC,
            ("app/src/web/codec.mind", TWO),
            ("app/Mind.toml", manifest.as_str()),
        ];
        refused(&files, &needles[..2]);
    }
    let one = listed(&lists[0][..2]);
    let files = [
        ("app/src/main.mind", short.as_str()),
        ("app/src/net/codec.mind", near),
        ("app/src/web/codec.mind", far),
        ("app/Mind.toml", one.as_str()),
    ];
    gives(&files, &[], 1);
}

#[test]
fn a_second_file_of_the_build_with_the_last_word_counts() {
    // `import codec;` finds net/codec.mind, and the build has web/codec/mod.mind too.
    let main = main_of(&["codec", "b"], "codec.wrap_one() + b.own()");
    let other = passes(&["import web.codec"]);
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/b.mind", other.as_str()),
        CODEC,
        ("app/src/web/codec/mod.mind", TWO),
    ];
    refused(&files, &[files[2].0, files[3].0]);
    files[3].1 = EXTRA;
    gives(&files, &[], 1);
    let main = main_of(&["codec"], "wrap_one()");
    files[0].1 = main.as_str();
    // A link with the name leads to another file.
    let linked = [files[0], CODEC, ("app/src/b.mind", TWO)];
    for (link, target) in [
        ("app/src/web/codec.mind", "../b.mind"),
        ("app/src/net/codec/mod.mind", "../../b.mind"),
    ] {
        refused_with(&linked, &[(link, target)], &[CODEC.0, link]);
    }
    gives(&linked, &[("app/src/web/other.mind", "../b.mind")], 1);
}
