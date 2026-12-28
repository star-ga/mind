// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One module name of a project means one file (`E2046`).
//!
//! Where two files can answer an import of the root package, each command refuses the project
//! with one code and both files: `check` with no path, of a file and of a folder, both back ends,
//! `test`, and the commands of a workspace package. Beside each refusal stands the near program
//! that keeps its value.

#![cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]

mod common;
use common::{gate, mindc_bin};

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use tempfile::TempDir;

/// `(path below the test folder, text)`. `app` is the project, `lib` its path dependency.
type Files<'a> = &'a [(&'a str, &'a str)];
/// `(the link below the test folder, where it leads)`.
type Links<'a> = &'a [(&'a str, &'a str)];

const ONE: &str = "pub fn wrap_one() -> i64 {\n    return 1;\n}\n";
const TWO: &str = "pub fn wrap_one() -> i64 {\n    return 2;\n}\n";
const EXTRA: &str = "pub fn extra() -> i64 {\n    return 9;\n}\n";

/// Each command that reads the program, from the folder of the project or of the workspace.
const COMMANDS: &[(&str, &[&str], i32)] = &[
    ("app", &["check", "--no-fmt", "--no-lint"], 1),
    ("app", &["check", "--no-fmt", "--no-lint", "."], 1),
    (
        "app",
        &["check", "--no-fmt", "--no-lint", "src/main.mind"],
        1,
    ),
    ("app", &["check", "--no-fmt", "--reporter", "json"], 1),
    (
        "app",
        &["build", "--backend", "mlir", "--no-cache", "--out", "t"],
        1,
    ),
    ("app", &["build", "--backend", "native", "--out", "t"], 3),
    ("app", &["run", "--backend", "mlir"], 1),
    ("app", &["test"], 1),
    (".", &["build", "--backend", "mlir", "--package", "app"], 1),
    (".", &["test", "--package", "app"], 1),
];

/// A program with `imports` whose `main` and whose test read `value`.
fn main_of(imports: &[&str], value: &str) -> String {
    let imports: String = imports.iter().map(|i| format!("import {i};\n")).collect();
    format!(
        "{imports}\nfn main() -> i64 {{\n    return {value};\n}}\n\n#[test]\nfn reads() -> i64 {{\n    \
         return {value} * 0;\n}}\n"
    )
}

fn write(base: &Path, files: Files, links: Links) {
    let put = |rel: &str, text: &str| {
        let path = base.join(rel);
        fs::create_dir_all(path.parent().expect("a folder")).expect("folder");
        fs::write(path, text).expect("write");
    };
    let has_lib = files.iter().any(|(rel, _)| rel.starts_with("lib/"));
    let on_lib = "[dependencies]\nlib = { path = \"../lib\" }\n\n";
    let manifest = |name: &str, deps: &str| {
        format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n{deps}[build]\nentry = \
             \"src/main.mind\"\n"
        )
    };
    put("Mind.toml", "[workspace]\nmembers = [\"app\"]\n");
    put(
        "app/Mind.toml",
        &manifest("app", if has_lib { on_lib } else { "" }),
    );
    if has_lib {
        put("lib/Mind.toml", &manifest("lib", ""));
        put(
            "lib/src/main.mind",
            "fn main() -> i64 {\n    return 0;\n}\n",
        );
    }
    for (rel, text) in files {
        put(rel, text);
    }
    for (link, target) in links {
        let link = base.join(link);
        fs::create_dir_all(link.parent().expect("a folder")).expect("folder");
        std::os::unix::fs::symlink(target, link).expect("link");
    }
    fs::create_dir_all(base.join("home")).expect("home");
    if has_lib {
        let lock = mindc(base, "app", &["lock"]);
        assert!(lock.status.success(), "{}", log(&lock));
    }
}

fn mindc(base: &Path, dir: &str, args: &[&str]) -> Output {
    Command::new(mindc_bin())
        .args(args)
        .current_dir(base.join(dir))
        .env("HOME", base.join("home"))
        .env("XDG_CACHE_HOME", base.join("home/.cache"))
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc")
}

fn log(out: &Output) -> String {
    let (out, err) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(out),
        String::from_utf8_lossy(err)
    )
}

/// Each command refuses the project with the code and each of `needles`, and writes no program.
#[track_caller]
fn refused(files: Files, needles: &[&str]) {
    let td = TempDir::new().expect("tempdir");
    write(td.path(), files, &[]);
    for (dir, args, status) in COMMANDS {
        let out = mindc(td.path(), dir, args);
        let text = log(&out);
        assert_eq!(out.status.code(), Some(*status), "{args:?}\n{text}");
        assert!(!text.contains("panicked"), "{args:?}\n{text}");
        assert!(!td.path().join("app/t").exists(), "{args:?}\n{text}");
        for needle in ["E2046"].iter().chain(needles) {
            assert!(
                text.contains(needle),
                "{needle:?} is absent: {args:?}\n{text}"
            );
        }
    }
}

/// `check` takes the project, and the program of the MLIR back end ends with `expected`.
#[track_caller]
fn gives(files: Files, links: Links, expected: i32) {
    let td = TempDir::new().expect("tempdir");
    write(td.path(), files, links);
    for (dir, args, _) in &COMMANDS[..3] {
        let out = mindc(td.path(), dir, args);
        assert!(out.status.success(), "{args:?}\n{}", log(&out));
    }
    let (dir, args, _) = COMMANDS[4];
    let out = mindc(td.path(), dir, args);
    if !gate::compiled("module_names_run", &out) {
        return;
    }
    assert!(out.status.success(), "{}", log(&out));
    let ran = Command::new(td.path().join("app/t")).status().expect("run");
    assert_eq!(ran.code(), Some(expected), "{}", log(&out));
}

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
}

#[test]
fn a_declared_list_has_one_file_for_each_module() {
    let manifest = |list: &str| {
        format!(
            "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n\n\
             [targets.cpu]\nbackend = \"cpu\"\nsources = [{list}]\n"
        )
    };
    let main = main_of(&["src.a"], "wrap_one()");
    let two = manifest("\"src/main.mind\", \"src/a.mind\", \"src/a/mod.mind\"");
    let mut files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", ONE),
        ("app/src/a/mod.mind", EXTRA),
        ("app/Mind.toml", two.as_str()),
    ];
    refused(&files, &["app/src/a.mind`", "app/src/a/mod.mind`"]);
    let one = manifest("\"src/main.mind\", \"src/a.mind\"");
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
    refused(
        &files,
        &["app/src/net/codec.mind", "lib/src/deep/codec.mind"],
    );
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
    // The file of the project has no such item, so the path means the other file.
    files[1].1 = EXTRA;
    gives(&files, &[], 2);
    // The method `p.rank()` is the function `pair_rank`.
    let rank =
        |value: &str| format!("pub fn pair_rank(p: i64) -> i64 {{\n    return {value};\n}}\n");
    let own = format!("{}pub fn make() -> i64 {{\n    return 0;\n}}\n", rank("1"));
    let other = rank("2");
    let main = "import net.codec.make;\n\npub struct Pair {\n    a: i64,\n}\n\nfn main() -> i64 {\n    \
                let p: Pair = Pair { a: 1 };\n    return p.rank();\n}\n";
    let files = [
        ("app/src/main.mind", main),
        ("app/src/net/codec.mind", own.as_str()),
        ("lib/src/net/codec/make.mind", other.as_str()),
    ];
    let td = TempDir::new().expect("tempdir");
    write(td.path(), &files, &[]);
    let out = mindc(td.path(), "app", COMMANDS[4].1);
    assert!(log(&out).contains("`pair_rank`"), "{}", log(&out));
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
    let util = TWO.replace('2', "3");
    let other = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/util.mind", util.as_str()),
        ("app/src/net/codec.mind", ONE),
        ("lib/src/codec.mind", EXTRA),
    ];
    gives(&other, &[], 3);
}

#[test]
fn a_module_of_the_project_and_of_a_dependency_is_refused_by_check_too() {
    let main = main_of(&["codec"], "wrap_one()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/codec.mind", ONE),
        ("lib/src/codec.mind", TWO),
    ];
    refused(
        &files,
        &[
            "app/src/codec.mind",
            "lib/src/codec.mind",
            "one source root only",
        ],
    );
}

#[test]
fn two_names_of_one_file_are_one_file() {
    let main = main_of(&["codec"], "wrap_one()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/net/codec.mind", ONE),
    ];
    gives(
        &files,
        &[("app/src/web/codec.mind", "../net/codec.mind")],
        1,
    );
    gives(&files, &[("app/src/web", "net")], 1);
    let main = main_of(&["a"], "wrap_one()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/src/a.mind", ONE),
    ];
    gives(&files, &[("app/src/a/mod.mind", "../a.mind")], 1);
    // Two dependencies on one folder, one of them through a link and `..`.
    let manifest = "[package]\nname = \"app\"\nversion = \"0.1.0\"\n\n[dependencies]\nlib = { path = \
                    \"../lib\" }\nagain = { path = \"./../app/../near\" }\n\n[build]\nentry = \
                    \"src/main.mind\"\n";
    let main = main_of(&["codec"], "wrap_one()");
    let files = [
        ("app/src/main.mind", main.as_str()),
        ("app/Mind.toml", manifest),
        ("lib/src/codec.mind", ONE),
    ];
    gives(&files, &[("near", "lib")], 1);
}

/// `tmpfs` lists the files of a folder in the order in which they were made.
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
            let td = TempDir::new().expect("tempdir");
            let files = [pair[0], pair[1], ("app/src/main.mind", main.as_str())];
            write(td.path(), &files, &[]);
            let real = td.path().canonicalize().expect("path");
            let out = mindc(td.path(), "app", COMMANDS[4].1);
            log(&out).replace(real.to_str().expect("text"), "")
        });
        assert!(texts[0].contains("E2046"), "{}", texts[0]);
        assert_eq!(texts[0], texts[1]);
    }
}
