// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `lib.mind` or `mod.mind` beside `main.mind`: both have the module path of their folder.
//!
//! No import can name one of the two alone. While no file imports the folder, the second one is
//! a file as any other beside the entry, with a module path of its own. An import of the folder
//! is refused in every command (`E2046`).

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
#[allow(dead_code)]
#[path = "common/module_rows.rs"]
mod module_rows;
use module_rows::*;
use std::process::Command;

const MAIN: &str = "app/src/main.mind";
const LIB: &str = "app/src/lib.mind";
const API: &str = "pub fn api() -> i64 {\n    return 9;\n}\n";

/// Each command takes the project, and the program ends with `expected`.
#[track_caller]
fn takes(files: Files, expected: i32) {
    gives(files, &[], expected);
    let td = made(files, &[]);
    let paths = files
        .iter()
        .filter_map(|(path, _)| path.strip_prefix("app/"));
    let commands = paths
        .filter(|path| path.ends_with(".mind"))
        .map(|path| vec!["check", "--no-fmt", "--no-lint", path])
        .chain([vec!["test"]]);
    for args in commands {
        let out = mindc(td.path(), "app", &args);
        let text = log(&out);
        // The test runner has no cast of an enum, in any project.
        let no_cast = args == ["test"] && text.contains("unsupported operation");
        assert!(out.status.success() || no_cast, "{args:?}\n{text}");
    }
    // The native build reads the project too. What it cannot compile yet is no matter of names.
    let (dir, args, _) = COMMANDS[5];
    let text = log(&mindc(td.path(), dir, args));
    assert!(!text.contains("E2046"), "{text}");
    let out = mindc(td.path(), "app", &["run", "--backend", "mlir"]);
    assert_eq!(out.status.code(), Some(expected), "{}", log(&out));
}

/// `main.mind` with `text` behind its import of a third file, `own`, and that file.
fn beside(list: Option<&[&str]>, value: &str, text: &str) -> [(String, String); 3] {
    let import = if list.is_some() { "src.own" } else { "own" };
    let main = main_of(&[import], &format!("({value} + own())")) + text;
    let own = "pub fn own() -> i64 {\n    return 0;\n}\n".to_string();
    let manifest = list.map_or_else(String::new, listed);
    [
        (MAIN.to_string(), main),
        ("app/src/own.mind".to_string(), own),
        ("app/Mind.toml".to_string(), manifest),
    ]
}

fn lent(files: &[(String, String)]) -> Vec<(&str, &str)> {
    let files = files.iter().filter(|(_, text)| !text.is_empty());
    files
        .map(|(path, text)| (path.as_str(), text.as_str()))
        .collect()
}

const LISTS: [&[&str]; 2] = [
    &["src/main.mind", "src/lib.mind", "src/own.mind"],
    &["src/lib.mind", "src/own.mind", "src/main.mind"],
];

/// A program text, its value, the value it gives and the text of `lib.mind`.
fn shared() -> Vec<(&'static str, &'static str, i32, String)> {
    let second = |text: &str| [text, API].concat();
    let tag =
        "\nenum E { A, B }\n\nfn go() -> i64 {\n    let e: E = E::B;\n    return e as i64;\n}\n";
    let other = "enum E { B, A }\n";
    let field = "\nstruct P { a: i64, b: i64 }\n\nfn go() -> i64 {\n    let p: P = P { a: 1, b: 2 };\n    \
                 return p.a;\n}\n";
    vec![
        ("", "5", 5, second("")),
        (
            "\nconst V: i64 = 5;\n",
            "V",
            5,
            second("pub const V: i64 = 2;\n"),
        ),
        (tag, "go()", 1, second(other)),
        (tag, "go()", 1, second("enum E { C, D }\n")),
        (field, "go()", 1, second("struct P { b: i64, a: i64 }\n")),
        (
            "\nfn low() -> i64 {\n    return 5;\n}\n",
            "low()",
            5,
            second("fn low() -> i64 {\n    return 2;\n}\n"),
        ),
    ]
}

#[test]
fn a_list_takes_two_root_files_that_nobody_imports() {
    for (text, value, expected, lib) in shared() {
        // The order of the list says nothing.
        for list in &LISTS[..if text.contains("E::B") { 2 } else { 1 }] {
            let files = beside(Some(list), value, text);
            takes(&[&lent(&files)[..], &[(LIB, &lib)]].concat(), expected);
        }
    }
    let list = ["src/main.mind", "src/mod.mind", "src/own.mind"];
    let files = beside(Some(&list), "5", "");
    let second = ("app/src/mod.mind", API);
    takes(&[&lent(&files)[..], &[second]].concat(), 5);
}

#[test]
fn a_test_file_beside_the_list_can_import_the_folder() {
    let main = main_of(&[], "5") + "\npub const V: i64 = 1;\n";
    let lib = "pub const V: i64 = 5;\n";
    let list = listed(&["src/main.mind", "src/lib.mind"]);
    let test = "import src;\n\n#[test]\nfn reads() {\n    assert(src.V == 1);\n}\n";
    let files = [
        (MAIN, main.as_str()),
        (LIB, lib),
        ("app/Mind.toml", list.as_str()),
        ("app/tests/t.mind", test),
    ];
    let td = made(&files, &[]);
    for args in [
        &["check", "--no-fmt", "tests/t.mind"][..],
        &["test", "tests/t.mind"],
    ] {
        let text = log(&mindc(td.path(), "app", args));
        assert!(text.contains("E2046"), "{args:?}\n{text}");
    }
    // The list itself has no such import.
    let (dir, args, _) = COMMANDS[4];
    assert!(mindc(td.path(), dir, args).status.success());
    let ran = Command::new(td.path().join("app/t")).status().expect("run");
    assert_eq!(ran.code(), Some(5));
}

#[test]
fn a_project_takes_two_root_files_that_nobody_imports() {
    for (text, value, expected, lib) in shared() {
        let files = beside(None, value, text);
        takes(&[&lent(&files)[..], &[(LIB, &lib)]].concat(), expected);
        if text.contains("E::B") {
            let second = ("app/src/mod.mind", lib.as_str());
            takes(&[&lent(&files)[..], &[second]].concat(), expected);
        }
    }
}

#[test]
fn the_second_root_file_is_a_file_as_any_other() {
    // A build and a check of the project find a function that one file has, without an import.
    let main = main_of(&[], "api()");
    for second in [LIB, "app/src/other.mind"] {
        let td = made(&[(MAIN, &main), (second, API)], &[]);
        for (dir, args, _) in [COMMANDS[0], COMMANDS[4]] {
            let out = mindc(td.path(), dir, args);
            assert!(out.status.success(), "{second} {args:?}\n{}", log(&out));
        }
        let ran = Command::new(td.path().join("app/t")).status().expect("run");
        assert_eq!(ran.code(), Some(9), "{second}");
    }
}

#[test]
fn an_import_of_the_folder_can_mean_either_root_file() {
    let main = main_of(&["own"], "own.own()") + "\npub const V: i64 = 1;\n";
    let lib = "pub const V: i64 = 5;\n";
    for (import, value) in [("crate", "crate.V"), ("crate.V", "V"), ("lib", "lib.V")] {
        let own = format!("import {import};\npub fn own() -> i64 {{\n    return {value};\n}}\n");
        let files = [
            (MAIN, main.as_str()),
            (LIB, lib),
            ("app/src/own.mind", own.as_str()),
        ];
        refused(&files, &["src/lib.mind`", "src/main.mind`", "rename"]);
    }
    // Alone, the entry is the module of that import.
    let own = "import crate;\npub fn own() -> i64 {\n    return V;\n}\n";
    gives(&[(MAIN, &main), ("app/src/own.mind", own)], &[], 1);
    let main = main.replace("import own", "import src.own");
    let own = own.replace("crate", "src");
    for list in LISTS {
        let list = listed(list);
        let files = [
            (MAIN, main.as_str()),
            (LIB, lib),
            ("app/src/own.mind", own.as_str()),
            ("app/Mind.toml", list.as_str()),
        ];
        refused(&files, &["src/lib.mind`", "src/main.mind`", "rename"]);
    }
}

/// No import can write the path of the second root file, so the text on a value whose type its
/// module does not see names the types of the other files only.
#[test]
fn a_type_of_the_second_root_file_is_no_choice_of_an_import() {
    let point = |fields: &str| format!("pub struct P {{ {fields} }}\n");
    let own = point("x: i64, y: i64");
    let read = "fn main() -> i64 {\n    let r = kz.r();\n    return r.v.x;\n}\n";
    let main = format!("import ka;\nimport kz;\n\n{own}\n{read}");
    let kc = point("y: i64, x: i64") + "\npub fn p() -> P {\n    return P { y: 2, x: 1 };\n}\n";
    let kz = "import ka;\nimport kc;\n\npub fn r() -> ka.R {\n    return ka.R { v: kc.p() };\n}\n";
    let lib = point("z: i64, x: i64");
    let files = [
        (MAIN, main.as_str()),
        (LIB, lib.as_str()),
        ("app/src/ka.mind", "pub struct R { v: P }\n"),
        ("app/src/kc.mind", kc.as_str()),
        ("app/src/kz.mind", kz),
    ];
    let td = made(&files, &[]);
    let out = mindc(td.path(), "app", &["check", "--no-fmt"]);
    let text = log(&out);
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("(`kc.P`): `import kc;` and `kc.P`"), "{text}");
    assert!(!text.contains("crate/lib"), "{text}");
}
