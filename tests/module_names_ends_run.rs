// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An import of one word can mean each module whose path ends with that word (`E2046`).
//!
//! The link step finds a module by the last word of its path, so `web/codec/mod.mind` is an answer
//! to `import codec;` as `net/codec.mind` is, in the project and in each path dependency.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
#[path = "common/module_rows.rs"]
mod module_rows;
use module_rows::*;

const OWN: (&str, &str) = ("app/src/net/codec.mind", ONE);

/// A module with `imports` and the function `name`, which gives `value`.
fn module(imports: &[&str], name: &str, value: &str) -> String {
    let lines: String = imports.iter().map(|i| format!("{i};\n")).collect();
    lines + &format!("pub fn {name}() -> i64 {{\n    return {value};\n}}\n")
}

#[test]
fn a_folder_module_of_a_dependency_is_an_answer_too() {
    let main = main_of(&["codec", "x"], "codec.wrap_one() + x()");
    let reach = module(&["import web.codec"], "x", "0");
    let passes = module(&["pub import web.inner"], "deep", "0");
    let mut files = vec![
        ("app/src/main.mind", main.as_str()),
        ("lib/src/x.mind", reach.as_str()),
        OWN,
        ("lib/src/web/codec/mod.mind", TWO),
    ];
    for file in [
        "lib/src/web/codec/mod.mind",
        "lib/src/web/codec/lib.mind",
        "lib/src/web.codec.mind",
    ] {
        files[3].0 = file;
        refused(&files, &[OWN.0, file, "`import net.codec;`"]);
    }
    for (imports, value) in [
        (["codec as c", "x"], "c.wrap_one() + x()"),
        (["codec", "x"], "wrap_one() + x()"),
    ] {
        let main = main_of(&imports, value);
        let main = ("app/src/main.mind", main.as_str());
        refused(&[main, files[1], OWN, files[3]], &[OWN.0, files[3].0]);
    }
    // The whole path says the file. A module that nothing imports, or without the name, is none.
    let whole = main_of(&["net.codec", "x"], "codec.wrap_one() + x()");
    files[0].1 = whole.as_str();
    gives(&files, &[], 1);
    files[0].1 = main.as_str();
    files[3].1 = EXTRA;
    gives(&files, &[], 1);
    let alone = module(&[], "x", "0");
    (files[1].1, files[3].1) = (alone.as_str(), TWO);
    gives(&files, &[], 1);
    // The name stands behind the second file.
    (files[1].1, files[3].1) = (reach.as_str(), passes.as_str());
    files.push(("lib/src/web/inner.mind", TWO));
    refused(&files, &[OWN.0, files[3].0]);
}

#[test]
fn two_dependencies_can_answer_one_import() {
    let manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[dependencies]\nlib = { path = \
                    \"../lib\" }\nmore = { path = \"../more\" }\n\n[build]\nentry = \
                    \"src/main.mind\"\n";
    let more =
        "[package]\nname = \"more\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
    let main = main_of(&["codec", "web.codec as q"], "codec.wrap_one()");
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/Mind.toml", manifest),
        ("more/Mind.toml", more),
        (
            "more/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        ),
        ("lib/src/net/codec.mind", ONE),
        ("more/src/web/codec/mod.mind", TWO),
    ];
    let both = [files[4].0, files[5].0];
    refused(&files, &both);
    files[5].1 = EXTRA;
    gives(&files, &[], 1);
    // The import stands in one of the dependencies.
    let user = module(&["import codec"], "x", "codec.wrap_one()");
    let main = main_of(&["x", "web.codec as q"], "x()");
    (files[0].1, files[5].1) = (main.as_str(), TWO);
    let files = [&files[..], &[("lib/src/x.mind", user.as_str())]].concat();
    refused(&files, &both);
}

#[test]
fn an_import_of_a_dependency_does_not_mean_a_file_of_the_project() {
    let user = module(&["import codec"], "x", "codec.wrap_one()");
    let main = main_of(&["x", "web.codec as q"], "x()");
    let mut files = vec![
        ("app/src/main.mind", main.as_str()),
        ("app/src/web/codec/mod.mind", TWO),
        ("lib/src/x.mind", user.as_str()),
        ("lib/src/net/codec.mind", ONE),
    ];
    let both = [files[1].0, files[3].0, "path dependency `lib`"];
    refused(&files, &both);
    // The name goes on through the module of the dependency.
    let on = module(&["pub import codec"], "x", "0");
    let through = main_of(&["x", "web.codec as q"], "x.wrap_one()");
    (files[0].1, files[2].1) = (through.as_str(), on.as_str());
    refused(&files, &both[..2]);
    // A file name in both packages, and the file of the project is in the build.
    (files[0].1, files[2].1) = (main.as_str(), user.as_str());
    files[1].0 = "app/src/web/codec.mind";
    refused(&files, &[files[1].0, files[3].0]);
    // Without the name the file of the project is no answer.
    (files[1].0, files[1].1) = (both[0], EXTRA);
    gives(&files, &[], 1);
    // Both files are in the dependency.
    let main = main_of(&["x", "y"], "x() + y()");
    let other = module(&["import web.codec"], "y", "0");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("lib/src/y.mind", other.as_str()),
        files[2],
        files[3],
        ("lib/src/web/codec/mod.mind", TWO),
    ];
    refused(
        &files,
        &[files[3].0, files[4].0, "`import crate.net.codec;`"],
    );
    gives(
        &[
            ("app/src/main.mind", &main_of(&["x"], "x()")),
            files[2],
            files[3],
        ],
        &[],
        1,
    );
    // The folder module of the dependency, and a file of the project with the word.
    let main = main_of(&["x", "y", "net.codec as q"], "x() + y()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", TWO),
        files[1],
        files[2],
        ("lib/src/web/codec/mod.mind", ONE),
    ];
    refused(&files, &[files[1].0, files[4].0]);
}

#[test]
fn two_folder_modules_say_no_module() {
    let near = "pub struct P {\n    a: i64,\n    b: i64,\n}\n\npub fn make() -> P {\n    return P { a: 1, b: \
                2 };\n}\n";
    let far = "pub struct P {\n    b: i64,\n    a: i64,\n}\n\npub fn other() -> P {\n    return P { a: 3, b: \
               4 };\n}\n";
    let go = "\nfn go() -> i64 {\n    let p: P = make();\n    return p.a;\n}\n";
    let (short, whole) = (
        main_of(&["codec"], "go()") + go,
        main_of(&["src.net.codec"], "go()") + go,
    );
    let all = [
        "src/main.mind",
        "src/net/codec/mod.mind",
        "src/web/codec/mod.mind",
    ];
    let both = ["app/src/net/codec/mod.mind", "app/src/web/codec/mod.mind"];
    let twice = main_of(&["codec"], "codec.wrap_one()");
    for list in [all, [all[0], all[2], all[1]], [all[2], all[1], all[0]]] {
        let manifest = listed(&list);
        let mut files = [
            ("app/src/main.mind", short.as_str()),
            (both[0], near),
            (both[1], far),
            ("app/Mind.toml", manifest.as_str()),
        ];
        refused(&files, &[both[0], both[1], "`import src.net.codec;`"]);
        files[0].1 = whole.as_str();
        gives(&files, &[], 1);
        (files[0].1, files[1].1, files[2].1) = (twice.as_str(), ONE, TWO);
        refused(&files, &both);
    }
    // With no list, when another file brings one of them into the build, or both.
    for imports in [
        &["import web.codec"][..],
        &["import web.codec", "import net.codec as n"],
    ] {
        let main = main_of(&["codec", "b"], "codec.wrap_one() + b.own()");
        let other = module(imports, "own", "0");
        let files = [
            ("app/src/main.mind", main.as_str()),
            ("app/src/b.mind", other.as_str()),
            (both[0], ONE),
            (both[1], TWO),
        ];
        refused(&files, &both);
    }
}

#[test]
fn a_name_that_both_files_take_from_one_module_tells_nothing() {
    let main = main_of(
        &["codec", "util", "b"],
        "codec.wrap_one() + extra() + b.own()",
    );
    let other = module(&["import web.codec"], "own", "0");
    let uses = module(&["import util"], "far", "extra()");
    let mut files = vec![
        ("app/src/main.mind", main.as_str()),
        ("app/src/b.mind", other.as_str()),
        ("app/src/util.mind", EXTRA),
        OWN,
        ("app/src/web/codec/mod.mind", uses.as_str()),
    ];
    gives(&files, &[], 10);
    // It comes through a module that passes it on.
    let on = module(&["pub import util"], "mid", "0");
    let main = main_of(&["codec", "a", "b"], "codec.wrap_one() + extra() + b.own()");
    let (main, on) = (
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", on.as_str()),
    );
    gives(&[&[main, on], &files[1..]].concat(), &[], 10);
    // One file under two module paths is one file.
    let text = module(&["import util"], "wrap_one", "extra()");
    files.truncate(3);
    files.push((OWN.0, text.as_str()));
    let main = main_of(&["codec", "b"], "codec.wrap_one() + b.own()");
    files[0].1 = main.as_str();
    gives(
        &files,
        &[("app/src/web/codec/mod.mind", "../../net/codec.mind")],
        9,
    );
}

#[test]
fn a_method_and_a_test_file_read_a_name_too() {
    // `p.rank()` is the function `pair_rank`.
    let rank = |x: &str| format!("pub fn pair_rank(p: i64) -> i64 {{\n    return {x};\n}}\n");
    let (near, far) = (rank("1"), rank("2"));
    let go = "\npub struct Pair {\n    a: i64,\n}\n\nfn go() -> i64 {\n    let p: Pair = Pair { a: 1 };\n    \
              return p.rank();\n}\n";
    let main = main_of(&["codec"], "go()") + go;
    let both = ["app/src/net/codec/mod.mind", "app/src/web/codec/mod.mind"];
    let list = listed(&[
        "src/main.mind",
        "src/net/codec/mod.mind",
        "src/web/codec/mod.mind",
    ]);
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        (both[0], near.as_str()),
        (both[1], far.as_str()),
        ("app/Mind.toml", list.as_str()),
    ];
    refused(&files, &both);
    files[2].1 = EXTRA;
    gives(&files, &[], 1);
    // A test file beside the list has the import.
    let plain = main_of(&[], "5");
    files[0].1 = plain.as_str();
    (files[1].1, files[2].1) = (ONE, TWO);
    for (import, status) in [("codec", 1), ("src.net.codec", 0)] {
        let test = format!(
            "import {import};\n\n#[test]\nfn reads() -> i64 {{\n    return wrap_one() - 1;\n}}\n"
        );
        let beside = [&files[..], &[("app/tests/t.mind", test.as_str())]].concat();
        let td = made(&beside, &[]);
        for command in [&["check", "--no-fmt", "--no-lint"][..], &["test"]] {
            let out = mindc(td.path(), "app", &[command, &["tests/t.mind"]].concat());
            let text = log(&out);
            assert_eq!(out.status.code(), Some(status), "{text}");
            let named = both.iter().all(|file| text.contains(file));
            assert_eq!(text.contains("E2046") && named, status == 1, "{text}");
        }
    }
}
