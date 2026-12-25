// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check <folder>` for a package with a path dependency.
//!
//! The folder form checks its files against one table of these files, so a
//! good call to a function of the dependency was an "unsupported call". Now a
//! file with a type error is checked again in the scope that a check of it
//! alone has. Cases:
//!
//! 1. a good use is clean, a wrong one is an error, as in the file form;
//! 2. a file that was clean stays clean, also where the file form refuses it:
//!    with a missing or stale `Mind.lock`, and with a sibling that it does
//!    not import;
//! 3. a use that a build refuses stays an error;
//! 4. each file has the manifest of its own package, and no finding is
//!    reported for a file of the dependency;
//! 5. the places where a package that is read one time could give another
//!    answer than the file alone;
//! 6. `--fix`.

#![cfg(feature = "cross-module-imports")]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use tempfile::TempDir;

const HELPER: &str = "pub fn add_one(x: i64) -> i64 {\n    x + 1\n}\n";
const GOOD: &str = "import helper;\n\nfn main() -> i64 {\n    helper.add_one(41)\n}\n";
const ZERO: &str = "fn main() -> i64 {\n    0\n}\n";
const TWO: &str = "pub fn two() -> i64 {\n    2\n}\n";
const A: &str = "import helper;\n\npub fn one() -> i64 {\n    helper.add_one(0)\n}\n";
const MAIN: &str =
    "import a;\nimport helper;\n\nfn main() -> i64 {\n    helper.add_one(a.one())\n}\n";

type Answer = (Option<i32>, String, String);

fn write(root: &Path, rel: &str, text: &str) {
    let path = root.join(rel);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, text).unwrap();
}

fn manifest(base: &Path, name: &str, deps: &str) {
    let text = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n{deps}"
    );
    write(base, &format!("{name}/Mind.toml"), &text);
}

/// Exit code, stdout and stderr of `mindc <args>` in `dir`.
fn mindc(dir: &Path, args: &[&str]) -> Answer {
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .current_dir(dir)
        .args(args)
        .env_remove("MINDC_TRUST_DIR")
        .output()
        .expect("spawn mindc");
    // The folder form prints the separator of the system, a path that the test gives has `/`.
    // In JSON a `\\` is written twice.
    let text = |bytes: &[u8]| {
        let text = String::from_utf8_lossy(bytes);
        if cfg!(windows) {
            text.replace("\\\\", "/").replace('\\', "/")
        } else {
            text.into_owned()
        }
    };
    (out.status.code(), text(&out.stdout), text(&out.stderr))
}

fn lock(app: &Path) {
    let (code, _, err) = mindc(app, &["lock"]);
    assert_eq!(code, Some(0), "mindc lock: {err}");
}

/// `<base>/app` with `files`, locked, that depends on `<base>/lib`.
fn app(base: &Path, files: &[(&str, &str)]) -> PathBuf {
    manifest(base, "lib", "");
    write(base, "lib/src/main.mind", ZERO);
    write(base, "lib/src/helper.mind", HELPER);
    let deps = "\n[dependencies]\nlib = { path = \"../lib\" }\n";
    manifest(base, "app", deps);
    let app = base.join("app");
    for (rel, text) in files {
        write(&app, rel, text);
    }
    lock(&app);
    app
}

fn mind_files(dir: &Path, rel: &str, out: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let name = format!("{rel}/{}", entry.file_name().to_str().unwrap());
        if entry.path().is_dir() {
            mind_files(&entry.path(), &name, out);
        } else if name.ends_with(".mind") {
            out.push(name);
        }
    }
}

/// The folder form gives what the files give one by one. Returns its status and text.
fn as_one_by_one(dir: &Path) -> (Option<i32>, String) {
    let mut files = Vec::new();
    mind_files(dir, ".", &mut files);
    files.sort_by_key(|file| PathBuf::from(file));
    assert!(files.len() > 1, "{files:?}");
    let (mut code, mut text) = (Some(0), String::new());
    for file in &files {
        let (one, out, err) = mindc(dir, &["check", file]);
        assert_eq!(err, "", "{file}");
        code = code.max(one);
        text.push_str(&out);
    }
    let (folder, out, err) = mindc(dir, &["check", "."]);
    assert_eq!((folder, out.as_str()), (code, text.as_str()), "{err}");
    (folder, out)
}

/// Both forms give `code` for `files`, and the text has each of `findings`.
fn case(files: &[(&str, &str)], code: i32, findings: &[&str]) {
    let td = TempDir::new().unwrap();
    let (got, out) = as_one_by_one(&app(td.path(), files));
    assert_eq!(got, Some(code), "{out}");
    for finding in findings {
        assert!(out.contains(finding), "{finding}: {out}");
    }
}

#[test]
fn a_use_of_a_dependency_has_the_answer_of_the_file_form() {
    for (main, code, finding) in [
        (GOOD.to_string(), 0, ""),
        (GOOD.replace("helper.add_one", "add_one"), 0, ""),
        (GOOD.replace("41", "missing_name"), 1, "missing_name"),
        (GOOD.replace("41", "41, 1"), 1, "add_one"),
        (GOOD.replace("add_one", "add_two"), 1, "add_two"),
    ] {
        let td = TempDir::new().unwrap();
        let app = app(
            td.path(),
            &[("src/main.mind", &main), ("src/other.mind", TWO)],
        );
        for flags in [&["check"][..], &["check", "--reporter", "json"]] {
            let run = |path: &[&str]| mindc(&app, &[flags, path].concat());
            let folder = run(&["."]);
            assert_eq!(folder.0, Some(code), "{main}\n{folder:?}");
            assert!(folder.1.contains(finding), "{main}\n{folder:?}");
            assert_eq!(folder, run(&["./src/main.mind"]), "{main}");
            // With no path the check takes the source set of the project.
            let (got, out, err) = run(&[]);
            assert_eq!(got, Some(code), "no path: {main}\n{out}{err}");
        }
    }
}

/// A lock that does not match, for a package that was clean without a true one.
fn break_lock(app: &Path, how: &str) {
    match how {
        "true" => {}
        "missing" => fs::remove_file(app.join("Mind.lock")).unwrap(),
        "stale" => write(app, "../lib/src/helper.mind", &format!("{HELPER}\n")),
        other => panic!("no such lock: {other}"),
    }
}

#[test]
fn a_file_that_was_clean_stays_clean() {
    let unused = "./src/main.mind:1:1: warn: unused import `helper` [lint::unused_import]\n";
    let import = format!("import helper;\n\n{ZERO}");
    let sibling = ZERO.replace('0', "two()");
    let shared = ZERO.replace('0', "add_one(40, 2)");
    let pair = "pub fn add_one(x: i64, y: i64) -> i64 {\n    x + y\n}\n";
    // The last value: the file form refuses the same file.
    for (note, main, other, locks, out, file_refuses) in [
        ("no use", ZERO, TWO, &["missing", "stale"][..], "", false),
        (
            "no call",
            import.as_str(),
            TWO,
            &["missing", "stale"][..],
            unused,
            true,
        ),
        (
            "a sibling, no import",
            sibling.as_str(),
            TWO,
            &["true"][..],
            "",
            true,
        ),
        (
            "the name is in both",
            shared.as_str(),
            pair,
            &["true"][..],
            "",
            true,
        ),
    ] {
        for how in locks {
            let td = TempDir::new().unwrap();
            let files = [("src/main.mind", main), ("src/other.mind", other)];
            let app = app(td.path(), &files);
            break_lock(&app, how);
            let folder = mindc(&app, &["check", "."]);
            let clean = (Some(0), out.to_string(), String::new());
            assert_eq!(folder, clean, "{note}, {how}");
            let (code, _, _) = mindc(&app, &["check", "--fix", "."]);
            assert_eq!(code, Some(i32::from(!out.is_empty())), "{note}, {how}");
            let (code, _, _) = mindc(&app, &["check", "./src/main.mind"]);
            assert_eq!(code == Some(1), file_refuses, "{note}, {how}");
        }
    }
}

#[test]
fn a_use_that_a_build_refuses_stays_an_error() {
    let no_import = GOOD
        .replace("import helper;\n\n", "")
        .replace("helper.", "");
    let sibling = GOOD.replace("41", "two()");
    for (main, how, finding) in [
        (no_import.as_str(), "true", "unsupported call to `add_one`"),
        (sibling.as_str(), "true", "unsupported call to `two`"),
        (GOOD, "missing", "unsupported call to `add_one`"),
        (GOOD, "stale", "unsupported call to `add_one`"),
    ] {
        let td = TempDir::new().unwrap();
        let app = app(
            td.path(),
            &[("src/main.mind", main), ("src/other.mind", TWO)],
        );
        break_lock(&app, how);
        let (code, out, err) = mindc(&app, &["check", "."]);
        assert_eq!(code, Some(1), "{main}, {how}: {out}{err}");
        assert!(out.contains(finding), "{main}, {how}: {out}{err}");
        assert_eq!(out.matches("unsupported").count(), 1, "{main}: {out}");
    }
}

#[test]
fn a_finding_in_a_file_of_the_dependency_is_not_reported() {
    let td = TempDir::new().unwrap();
    let files = [("src/main.mind", GOOD), ("src/other.mind", TWO)];
    let app = app(td.path(), &files);
    let broken = format!("{HELPER}\nfn broken() -> i64 {{\n    missing_name\n}}\n");
    write(td.path(), "lib/src/helper.mind", &broken);
    lock(&app);
    // Control: the dependency does have a finding.
    let (code, out, _) = mindc(&td.path().join("lib"), &["check", "."]);
    assert_eq!(code, Some(1));
    assert!(out.contains("missing_name"), "{out}");
    assert_eq!(as_one_by_one(&app), (Some(0), String::new()));
}

#[test]
fn each_file_has_the_manifest_of_its_own_package() {
    // `add_one` of the second dependency takes two arguments, so a file with the scope of the
    // other package has another answer. The files of the dependencies are in the folder too.
    let td = TempDir::new().unwrap();
    let ws = td.path();
    // The search for a manifest above the current folder needs the root of a repository.
    fs::create_dir_all(ws.join(".git")).unwrap();
    app(ws, &[("src/main.mind", GOOD), ("src/a.mind", A)]);
    let pair_call = GOOD.replace("41", "41, 1");
    let files = [("src/main.mind", pair_call.as_str()), ("src/a.mind", A)];
    let two = app(&ws.join("two"), &files);
    let pair = "pub fn add_one(x: i64, y: i64) -> i64 {\n    x + y\n}\n";
    write(ws, "two/lib/src/helper.mind", pair);
    lock(&two);
    let (code, out) = as_one_by_one(ws);
    assert_eq!(code, Some(1), "{out}");
    assert!(out.contains("./two/app/src/a.mind:"), "{out}");
    assert!(!out.contains("two/app/src/main.mind"), "{out}");
    assert!(!out.contains("./app/"), "{out}");
}

#[test]
fn an_import_back_to_the_checked_file() {
    let a = "import b;\nimport helper;\n\npub struct P {\n    x: i64,\n}\n\npub type Q = b.R\n\npub fn px(p: P) -> i64 {\n    helper.add_one(p.x)\n}\n";
    let b = "import a;\nimport helper;\n\npub struct R {\n    y: i64,\n}\n\npub type S = a.P\n\npub fn ry(r: R) -> i64 {\n    helper.add_one(a.px(P { x: r.y }))\n}\n";
    let main = "import a;\nimport b;\nimport helper;\n\nfn main() -> i64 {\n    helper.add_one(b.ry(R { y: 41 }))\n}\n";
    let of = |a: &str, b: &str, code, findings: &[&str]| {
        let files = [
            ("src/main.mind", main),
            ("src/a.mind", a),
            ("src/b.mind", b),
        ];
        case(&files, code, findings);
    };
    of(a, b, 0, &[]);
    let a = a.replace("p.x)", "b.ry(1, 2))");
    let b = b.replace("a.px(", "a.px(1, ");
    of(&a, &b, 1, &["function `ry` expects 1", "./src/b.mind:"]);
}

#[test]
fn a_file_name_that_two_modules_have_and_an_import_by_name_or_item() {
    let left = A.replace("one()", "left()");
    let right = "import helper;\n\npub fn right(x: i64) -> i64 {\n    helper.add_one(x)\n}\n";
    let main = "import helper;\nimport x.util;\nimport y.util;\n\nfn main() -> i64 {\n    helper.add_one(left() + right(1))\n}\n";
    let one = main.replace("import y.util;\n", "");
    for (main, code, findings) in [
        (main, 0, &[][..]),
        (one.as_str(), 1, &["unsupported call to `right`"][..]),
    ] {
        let files = [
            ("src/main.mind", main),
            ("src/x/util.mind", left.as_str()),
            ("src/y/util.mind", right),
        ];
        case(&files, code, findings);
    }
    let low = A.replace("one()", "low()");
    let main = "import a.one;\nimport deep;\nimport helper;\n\nfn main() -> i64 {\n    helper.add_one(deep.low() + one())\n}\n";
    let files = [
        ("src/main.mind", main),
        ("src/a.mind", A),
        ("src/x/deep.mind", low.as_str()),
    ];
    case(&files, 0, &[]);
}

#[test]
fn a_struct_and_a_constant_of_several_modules() {
    let layout = |field: &str| {
        format!(
            "import helper;\n\npub struct T {{\n    {field}: i64,\n}}\n\npub fn {field}_of(t: T) -> i64 {{\n    helper.add_one(t.{field})\n}}\n"
        )
    };
    let main = "import a;\nimport c;\nimport helper;\n\nfn main() -> i64 {\n    let t = T { r: 41 };\n    helper.add_one(t.r)\n}\n";
    let (p, q, r) = (layout("p"), layout("q"), layout("r"));
    let files = [
        ("src/main.mind", main),
        ("src/a.mind", p.as_str()),
        ("src/b.mind", q.as_str()),
        ("src/c.mind", r.as_str()),
    ];
    case(&files, 0, &[]);
    let limit = |value: &str, name: &str| {
        format!(
            "import helper;\n\npub const LIMIT: i64 = {value};\n\npub fn {name}() -> i64 {{\n    helper.add_one(LIMIT)\n}}\n"
        )
    };
    let main = "import a;\nimport b;\nimport helper;\n\nfn main() -> i64 {\n    helper.add_one(LIMIT + a.LIMIT + one() + two())\n}\n";
    for (a, b) in [("3", "3"), ("3", "4"), ("1 + 2", "4"), ("BASE", "1 + 3")] {
        let (a, b) = (limit(a, "one"), limit(b, "two"));
        let files = [
            ("src/main.mind", main),
            ("src/a.mind", a.as_str()),
            ("src/b.mind", b.as_str()),
        ];
        case(&files, 1, &["unknown identifier `LIMIT`"]);
    }
}

#[test]
fn a_file_outside_of_the_source_set() {
    let stray = MAIN.replace("a.one()", "a.two()");
    let files = [
        ("src/main.mind", MAIN),
        ("src/a.mind", A),
        ("src/more/stray.mind", stray.as_str()),
        ("tests/t.mind", MAIN),
    ];
    case(&files, 1, &["./src/more/stray.mind:"]);
}

#[test]
fn a_module_that_does_not_parse_leaves_the_findings_as_they_were() {
    let td = TempDir::new().unwrap();
    let files = [("src/main.mind", MAIN), ("src/a.mind", "fn broken( {\n")];
    let app = app(td.path(), &files);
    let (code, out, err) = mindc(&app, &["check", "."]);
    assert_eq!(code, Some(1), "{err}");
    for finding in ["./src/a.mind:", "unsupported call to `add_one`"] {
        assert!(out.contains(finding), "{finding}: {out}");
    }
}

#[test]
fn fix_sees_the_dependency_after_the_files_are_written() {
    let td = TempDir::new().unwrap();
    let drifted = A.replace("    helper", "        helper");
    let files = [("src/main.mind", MAIN), ("src/a.mind", drifted.as_str())];
    let app = app(td.path(), &files);
    let (code, out, err) = mindc(&app, &["check", "--fix", "."]);
    assert_eq!(code, Some(0), "{out}{err}");
    assert_eq!(fs::read_to_string(app.join("src/a.mind")).unwrap(), A);
    assert_eq!(as_one_by_one(&app), (Some(0), String::new()));
    // A wrong call is still a finding.
    write(&app, "src/a.mind", &A.replace("(0)", "(0, 1)"));
    let (code, out, err) = mindc(&app, &["check", "--fix", "."]);
    assert_eq!(code, Some(1), "{out}{err}");
    assert!(out.contains("Fixed 0 files"), "{out}{err}");
}
