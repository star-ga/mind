// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! In a file with an import a blank between a name and `.name` stays.
//!
//! `color .x` is the field `x` of the local `color`. `color.x` is a variant when an imported
//! module has an enum `color`. The formatter sees one file and not that enum, so it keeps the
//! blank after each name.

// The programs import a module, which needs the project resolver.
#![cfg(feature = "cross-module-imports")]

use std::path::{Path, PathBuf};
use std::process::Command;

use super::{assert_items, common};

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
const SHADES: &str = "pub enum color {\n    Red,\n    Green,\n}\n\n\
     pub fn deep() -> i64 {\n    return 3;\n}\n\npub const LIMIT: i64 = 4\n";

fn mindc(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .arg("src/main.mind")
        .current_dir(dir)
        .output()
        .expect("run mindc");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// A new project with the module `shades` in `folder` of the scratch folder `name`, and its entry file.
fn project(name: &str, folder: &str, shades: &str) -> (PathBuf, PathBuf) {
    let dir = common::scratch_dir(name).join(folder);
    std::fs::create_dir_all(dir.join("src")).expect("folder");
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::write(dir.join("Mind.toml"), MANIFEST).expect("write");
    std::fs::write(dir.join("src/shades.mind"), shades).expect("write");
    let main = dir.join("src/main.mind");
    (dir, main)
}

/// The program checks and gives 7 + 8 + 1 + 3 + 4 before and after each command that lays it out.
#[test]
fn a_field_of_a_local_does_not_become_a_variant_of_an_imported_enum() {
    let program = |body: &str| {
        format!(
            "import shades;\n\nstruct T {{\n    x: i64,\n}}\n\nstruct S {{\n    x: i64,\n    y: T,\n    \
             z: (i64, i64),\n}}\n\nfn score() -> i64 {{\n    \
             let mut color: S = S {{ x: 0, y: T {{ x: 8 }}, z: (1, 2) }};\n{body}}}\n\n\
             #[test]\nfn parity() {{\n    let got: i64 = score();\n    assert got == 23, \"score\";\n}}\n"
        )
    };
    let source = program(
        "    color .x = 2 ;\n    color  .x += 5;\n    return color .x + color\n        .y .x + \
         color .z .0 + shades.deep() + shades.LIMIT;\n",
    );
    let want = program(
        "    color .x = 2;\n    color .x += 5;\n    return color .x + color .y.x + color .z.0 + \
         shades.deep() + shades.LIMIT;\n",
    );
    for command in [["fmt"].as_slice(), &["check", "--fix"]] {
        let (dir, main) = project("fmt_split_names", &command.join(""), SHADES);
        std::fs::write(&main, &source).expect("write");
        let program_is_right = |when: &str| {
            let (code, text) = mindc(&dir, &["check", "--no-fmt", "--no-lint"]);
            assert_eq!(code, Some(0), "{command:?}, {when}: {text}");
            let (code, text) = mindc(&dir, &["test"]);
            assert_eq!(code, Some(0), "{command:?}, {when}: {text}");
        };
        program_is_right("before");
        let (code, text) = mindc(&dir, command);
        assert_eq!(code, Some(0), "{command:?}: {text}");
        program_is_right("after");
        assert_eq!(std::fs::read_to_string(&main).expect("read"), want);
        // The local stands before the enum of the other module, so the joined form is the same
        // program.
        std::fs::write(&main, want.replace(" .x", ".x")).expect("write");
        program_is_right("joined");
        // Control: with another value in one field the check of the result fails.
        std::fs::write(&main, want.replace("color .x = 2;", "color .x = 3;")).expect("write");
        assert_eq!(
            mindc(&dir, &["test"]).0,
            Some(1),
            "{command:?}: the control"
        );
    }
}

/// `shades .Dark` is the constant of the module, 9, and `shades.Dark` is a variant of its enum
/// `shades`.
///
/// Mutant: let `flat` join a word and the `.` after a blank.
#[test]
fn a_member_of_a_module_does_not_become_a_variant_of_its_enum() {
    let shades = "pub enum shades {\n    Light,\n    Dark(i64),\n}\n\npub const Dark: i64 = 9\n";
    let want = "import shades;\n\nfn dark() -> i64 {\n    return shades .Dark;\n}\n\n\
                #[test]\nfn parity() {\n    assert dark() == 9, \"dark\";\n}\n";
    for command in [["fmt"].as_slice(), &["check", "--fix"]] {
        let (dir, main) = project("fmt_split_module", &command.join(""), shades);
        std::fs::write(&main, want.replace("return shades .", "return  shades\n ."))
            .expect("write");
        for step in [&["test"], command, &["test"]] {
            let (code, text) = mindc(&dir, step);
            assert_eq!(code, Some(0), "{command:?}, {step:?}: {text}");
        }
        assert_eq!(std::fs::read_to_string(&main).expect("read"), want);
        // Control: the joined form is another program.
        std::fs::write(&main, want.replace("shades .", "shades.")).expect("write");
        assert_eq!(mindc(&dir, &["test"]).0, Some(1));
    }
}

/// The same texts as in the formatter in MIND, tools/fmt_check/check_items.mind.
#[test]
fn a_name_keeps_its_blank_in_a_file_with_an_import() {
    let same = [
        "import shades;\n\nfn f() -> i64 {\n    Color .x\n}\n",
        "fn f() -> i64 {\n    import shades;\n    color .x = 1;\n    color .x.y + color .g(1)\n}\n",
    ];
    for text in same {
        assert_items(&[(text, text)]);
    }
    assert_items(&[
        (
            "use shades;\nlet a = Color\n  .x",
            "import shades;\nlet a = Color .x\n",
        ),
        ("let a = Color .x", "let a = Color.x\n"),
        // `m .K` is a member of the module `m`. An enum `m` in that module has the variant `m.K`.
        (
            "import m;\nlet a = m .K + m\n .g(1) + m.K",
            "import m;\nlet a = m .K + m .g(1) + m.K\n",
        ),
        // A line end after a name, and what is no name.
        (
            "import m;\nlet a = b(1) .c + b[0] .c + (b) .c + 5 .c(1) + b .0",
            "import m;\nlet a = b(1).c + b[0].c + (b).c + 5.c(1) + b .0\n",
        ),
        // An import in a closure or in a block counts for the whole file.
        (
            "let a = b .c;\nlet d = |b; e: i64| -> i64 { import m; e };",
            "let a = b .c\nlet d = |b; e: i64| -> i64 {\n    import m;\n    e\n}\n",
        ),
        (
            "let a = b .c;\nlet d = |b; e: i64| -> i64 { e };",
            "let a = b.c\nlet d = |b; e: i64| -> i64 {\n    e\n}\n",
        ),
    ]);
}

/// The other places where a blank before `.` or `::` could be joined take none.
#[test]
fn the_parser_takes_no_blank_in_any_other_path() {
    for text in [
        "let a = b ::c;",
        "let a = b:: c;",
        "let a = b. c;",
        "let a: m .T = b;",
        "match a {\n    E .V => 1,\n}",
        "match a {\n    E ::V => 1,\n}",
    ] {
        let source = format!("fn f() {{ {text} }}");
        let found = libmind::fmt::format_source(&source, &Default::default());
        assert!(
            matches!(found, Err(libmind::fmt::FmtError::ParseError(_))),
            "{text}: {found:?}"
        );
    }
}
