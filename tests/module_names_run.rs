// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One module name of a project means one file (`E2046`).
//!
//! Each command refuses a project where two files can answer an import, with both files in the
//! text. Beside each refusal stands the near program that keeps its value.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
#[path = "common/module_rows.rs"]
mod module_rows;
use module_rows::*;

#[test]
fn two_files_with_one_module_path_are_refused() {
    let main = main_of(&["a"], "extra()");
    // `a.mind` and `a/mod.mind` are `a`, also when only one of them has the name.
    let folder = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", ONE),
        ("app/src/a/mod.mind", EXTRA),
    ];
    refused(
        &folder,
        &["app/src/a.mind`", "app/src/a/mod.mind`", "rename"],
    );
    let main = main_of(&["x.y"], "wrap_one()");
    let dotted = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/x.y.mind", ONE),
        ("app/src/x/y.mind", TWO),
    ];
    refused(&dotted, &["app/src/x.y.mind`", "app/src/x/y.mind`"]);
    // Each file alone is the module, and a second one that no import reaches is no part of it.
    gives(&[folder[0], folder[2]], &[], 9);
    gives(&dotted[..2], &[], 1);
    let main = main_of(&[], "5");
    let unread = [("app/src/main.mind", main.as_str()), folder[1], folder[2]];
    gives(&unread, &[], 5);
    // The file name alone finds the module, with both of its files.
    let main = main_of(&["codec"], "wrap_one()");
    let short = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", ONE),
        ("app/src/net/codec/mod.mind", TWO),
    ];
    refused(
        &short,
        &["net/codec.mind`", "net/codec/mod.mind`", "rename"],
    );
    gives(&short[..2], &[], 1);
}

#[test]
fn a_declared_list_has_one_file_for_each_module() {
    let main = main_of(&["src.a"], "wrap_one()");
    let two = listed(&["src/main.mind", "src/a.mind", "src/a/mod.mind"]);
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", ONE),
        ("app/src/a/mod.mind", EXTRA),
        ("app/Mind.toml", two.as_str()),
    ];
    refused(&files, &["app/src/a.mind`", "app/src/a/mod.mind`"]);
    let one = listed(&["src/main.mind", "src/a.mind"]);
    files[3].1 = one.as_str();
    gives(&files, &[], 1);
}

#[test]
fn a_file_name_in_two_folders_says_no_module() {
    let main = main_of(&["codec"], "wrap_one()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", ONE),
        ("app/src/web/codec.mind", TWO),
    ];
    let both = [
        "app/src/net/codec.mind",
        "app/src/web/codec.mind",
        "`import net.codec;`",
    ];
    refused(&files, &both);
    gives(&files[..2], &[], 1);
    // The whole path says the file, also beside the short name, and an unread import says nothing.
    for (imports, value, expected) in [
        (&["web.codec"][..], "wrap_one()", 2),
        (&["codec", "net.codec"], "wrap_one()", 1),
        (&["codec"], "5", 5),
    ] {
        let main = main_of(imports, value);
        let mut files = files;
        files[0].1 = main.as_str();
        gives(&files, &[], expected);
    }
}

#[test]
fn a_dependency_does_not_answer_an_import_of_a_file_of_the_project() {
    let main = main_of(&["codec"], "wrap_one()");
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", ONE),
        ("lib/src/codec.mind", TWO),
    ];
    let both = [
        "app/src/net/codec.mind",
        "lib/src/codec.mind",
        "`import net.codec;`",
    ];
    refused(&files, &both);
    // Each whole path that the text names says one file. A name that only one of them has does too.
    for (imports, value, expected) in [
        (&["net.codec"][..], "wrap_one()", 1),
        (&["crate.codec"], "wrap_one()", 2),
        (&["codec"], "5", 5),
    ] {
        let main = main_of(imports, value);
        let mut files = files;
        files[0].1 = main.as_str();
        gives(&files, &[], expected);
    }
    files[0].1 = main.as_str();
    files[1].1 = EXTRA;
    gives(&files, &[], 2);
    files[1].1 = TWO;
    gives(&files, &[], 2);
    // Another name behind the module, a renamed import, and a dependency file in a folder.
    let main = main_of(&["codec as c"], "c.wrap_one()");
    files[0].1 = main.as_str();
    files[1].1 = ONE;
    refused(&files, &both);
    files[2].0 = "lib/src/deep/codec.mind";
    refused(&files, &["lib/src/deep/codec.mind"]);
    // One whole path in both packages.
    (files[1].0, files[2].0) = ("app/src/codec.mind", "lib/src/codec.mind");
    let one_root = [
        "app/src/codec.mind",
        "lib/src/codec.mind",
        "one source root only",
    ];
    refused(&files, &one_root);
}

#[test]
fn an_item_path_of_the_project_is_not_a_file_of_a_dependency() {
    let main = main_of(&["net.codec.wrap_one"], "wrap_one()");
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", ONE),
        ("lib/src/net/codec/wrap_one.mind", TWO),
    ];
    let both = ["app/src/net/codec.mind", "lib/src/net/codec/wrap_one.mind"];
    refused(&files, &both);
    gives(&files[..2], &[], 1);
    // The file of the project does not give the name that is read.
    files[1].1 = EXTRA;
    gives(&files, &[], 2);
    // The method `p.rank()` is the function `pair_rank`. No file has the item `tail`.
    let rank = |x: &str| format!("pub fn pair_rank(p: i64) -> i64 {{\n    return {x};\n}}\n");
    let (own, other) = (rank("1"), rank("2"));
    let go = "\npub struct Pair {\n    a: i64,\n}\n\nfn go() -> i64 {\n    let p: Pair = Pair { a: 1 };\n    \
              return p.rank();\n}\n";
    let main = main_of(&["net.codec.tail"], "go()") + go;
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", own.as_str()),
        ("lib/src/net/codec/tail.mind", other.as_str()),
    ];
    refused(&files, &["`pair_rank`", "lib/src/net/codec/tail.mind"]);
}

/// The name comes through an import of the file, or a file with no import of its own reads it.
#[test]
fn a_name_behind_the_file_of_the_project_counts_too() {
    let main = main_of(&["codec"], "wrap_one()");
    let behind = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", "pub import net.inner;\n"),
        ("app/src/net/inner.mind", ONE),
        ("lib/src/codec.mind", TWO),
    ];
    let both = ["app/src/net/codec.mind", "lib/src/codec.mind"];
    refused(&behind, &both);
    gives(&behind[..3], &[], 1);
    let main = main_of(&["b", "codec"], "go()");
    let beside = [
        ("app/src/main.mind", main.as_str()),
        (
            "app/src/b.mind",
            "pub fn go() -> i64 {\n    return wrap_one();\n}\n",
        ),
        ("app/src/net/codec.mind", ONE),
        ("lib/src/codec.mind", TWO),
    ];
    refused(&beside, &both);
    // Another import gives the name, so nothing is taken from either file.
    let main = main_of(&["codec", "util"], "util.wrap_one()");
    let other = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/util.mind", TWO),
        ("app/src/net/codec.mind", ONE),
        ("lib/src/codec.mind", EXTRA),
    ];
    gives(&other, &[], 2);
}

#[test]
fn two_names_of_one_file_are_one_file() {
    let main = main_of(&["codec"], "wrap_one()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", ONE),
    ];
    let link = [("app/src/web/codec.mind", "../net/codec.mind")];
    gives(&files, &link, 1);
    gives(&files, &[("app/src/web", "net")], 1);
    let short = main_of(&["a"], "wrap_one()");
    let mut files = [
        ("app/src/main.mind", short.as_str()),
        ("app/src/a.mind", ONE),
    ];
    gives(&files, &[("app/src/a/mod.mind", "../a.mind")], 1);
    let two = [files[0], files[1], ("app/src/b.mind", EXTRA)];
    let link = [("app/src/a/mod.mind", "../b.mind")];
    refused_with(&two, &link, &["app/src/a.mind", "app/src/a/mod.mind"]);
    let linked = main_of(&["x"], "x.wrap_one()");
    files[0].1 = linked.as_str();
    let links = [
        ("app/src/x.mind", "a.mind"),
        ("app/src/x/mod.mind", "../a.mind"),
    ];
    gives(&files, &links, 1);
    // Two dependencies on one folder, one of them through a link and `..`.
    let manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[dependencies]\nlib = { path = \
                    \"../lib\" }\nagain = { path = \"./../app/../near\" }\n\n[build]\nentry = \
                    \"src/main.mind\"\n";
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/Mind.toml", manifest),
        ("lib/src/codec.mind", ONE),
    ];
    gives(&files, &[("near", "lib")], 1);
}

#[test]
fn the_order_of_the_folder_says_nothing() {
    let main = main_of(&["codec", "a"], "wrap_one() + extra()");
    let stems = [
        ("app/src/net/codec.mind", ONE),
        ("app/src/web/codec.mind", TWO),
    ];
    let keys = [("app/src/a.mind", ONE), ("app/src/a/mod.mind", EXTRA)];
    for pair in [stems, keys] {
        let texts = [[pair[0], pair[1]], [pair[1], pair[0]]].map(|pair| {
            let files = [pair[0], pair[1], ("app/src/main.mind", main.as_str())];
            let td = made(&files, &[]);
            let real = td.path().canonicalize().expect("path");
            let out = mindc(td.path(), "app", COMMANDS[4].1);
            log(&out).replace(real.to_str().expect("text"), "")
        });
        assert!(texts[0].contains("E2046"), "{}", texts[0]);
        assert_eq!(texts[0], texts[1]);
    }
}
