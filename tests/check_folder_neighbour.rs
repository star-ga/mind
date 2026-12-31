// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc check <folder>` finds a function that a file beside gives without an `import`, also in a
//! file that has an error of its own.
//!
//! A file with a type error is checked a second time alone, for a good call to a path dependency
//! is an error in the table of the folder. Alone it does not see the files beside it, so each call
//! to one of their functions was one more error.

#![cfg(all(feature = "std-surface", feature = "cross-module-imports"))]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::process::Command;

const MANIFEST: &str =
    "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n";
const HELP: &str = "pub fn help(x: i64) -> i64 {\n    return x + 1;\n}\n";
const THIRD: &str = "pub fn third() -> i64 {\n    return help(1);\n}\n";
const MAIN: &str = "fn main() -> i64 {\n    return help(4) + help(5);\n}\n";

fn project(root: &Path, files: &[(&str, &str)]) {
    fs::create_dir_all(root.join("src")).expect("a folder");
    fs::write(root.join("Mind.toml"), MANIFEST).expect("the manifest");
    for (name, text) in files {
        fs::write(root.join("src").join(name), text).expect("a source");
    }
}

/// The lines of `mindc check` with `args` in the folder `dir`.
fn lines_of(dir: &Path, args: &[&str]) -> Vec<String> {
    let mindc = env!("CARGO_BIN_EXE_mindc");
    let all = [&["check", "--no-fmt", "--no-lint"], args].concat();
    let out = Command::new(mindc).args(all).current_dir(dir).output();
    let out = out.expect("mindc runs");
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    let lines: Vec<String> = text.lines().map(str::to_string).collect();
    assert_eq!(out.status.success(), lines.is_empty(), "{lines:?}");
    lines
}

/// The lines of the check of a project with `files`, by the folder and by the manifest.
fn check(files: &[(&str, &str)]) -> Vec<String> {
    let dir = tempfile::tempdir().expect("a folder");
    project(dir.path(), files);
    let folder = lines_of(dir.path(), &["src"]);
    let whole = lines_of(dir.path(), &[]);
    assert_eq!(folder.len(), whole.len(), "the project form differs");
    folder
}

#[test]
fn files_without_imports_are_clean() {
    let lines = check(&[
        ("help.mind", HELP),
        ("third.mind", THIRD),
        ("main.mind", MAIN),
    ]);
    assert_eq!(lines, Vec::<String>::new());
}

#[test]
fn an_error_of_a_file_makes_no_second_one_of_its_calls_to_a_neighbour() {
    for (body, code) in [
        ("return help(4) + help(5) + nowhere(5);", "E2003"),
        ("let a: u8 = help(4);\n    return help(5);", "E2001"),
        ("return help(4, 5) + help(6);", "E2005"),
    ] {
        let main = format!("fn main() -> i64 {{\n    {body}\n}}\n");
        let lines = check(&[
            ("help.mind", HELP),
            ("third.mind", THIRD),
            ("main.mind", &main),
        ]);
        // Two messages can stand at one place.
        let place = |line: &String| line.split(": error").next().map(str::to_string);
        let places: BTreeSet<_> = lines.iter().map(place).collect();
        assert_eq!(places.len(), 1, "{body}: {lines:?}");
        let first = &lines[0];
        assert!(
            first.contains("main.mind:2:") && first.contains(code),
            "{lines:?}"
        );
    }
}

#[test]
fn an_error_in_the_neighbour_stays_there() {
    let help = HELP.replace("x + 1", "nowhere(x)");
    let lines = check(&[
        ("help.mind", &help),
        ("third.mind", THIRD),
        ("main.mind", MAIN),
    ]);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].contains("help.mind:2:"), "{lines:?}");
}

/// Two numbers from memory. Where a text can stand in memory the comparison is refused, for it would
/// compare addresses; no text does here.
const READS: &str = "fn read(p: i64, q: i64) -> i64 {\n    let a = __mind_load_i64(p);\n    \
     let b = __mind_load_i64(q);\n    if a == b {\n        return 1;\n    }\n    return 0;\n}\n";

#[test]
fn a_program_that_keeps_a_text_is_no_doubt_about_the_numbers_of_another() {
    let tensor = "fn layer(x: tensor<f32[1, 1, 4, 4]>, w: tensor<f32[1, 1, 3, 3]>) -> \
                  tensor<f32[1, 1, 2, 2]> {\n    return conv2d(x, w, [1, 1], \"valid\");\n}\n";
    let keeps =
        "fn keep(p: i64, s: String) -> i64 {\n    __mind_store_i64(p, s);\n    return 0;\n}\n";
    for other in [tensor, keeps] {
        let lines = check(&[("main.mind", READS), ("other.mind", other)]);
        assert_eq!(lines, Vec::<String>::new(), "{other}");
    }
    // The doubt is a fact inside of one file.
    let lines = check(&[
        ("main.mind", &format!("{READS}\n{keeps}")),
        ("help.mind", HELP),
    ]);
    assert!(lines.len() == 1 && lines[0].contains("E2038"), "{lines:?}");
}

/// The value of a constant of the neighbour is known, also when nothing else is wrong in the file.
#[test]
fn a_constant_of_the_neighbour_below_zero_is_seen() {
    let marks = "pub const NONE = -1;\npub const FIVE = 5;\n";
    let main = |name: &str| {
        format!(
            "import marks;\n\nfn main() -> i64 {{\n    let t: u64 = 7;\n    \
             if t == {name} {{\n        return 1;\n    }}\n    return 0;\n}}\n"
        )
    };
    for (name, refused) in [
        ("marks.NONE", 1),
        ("marks.FIVE", 0),
        ("marks.NONE as u64", 0),
    ] {
        let lines = check(&[("marks.mind", marks), ("main.mind", &main(name))]);
        assert_eq!(lines.len(), refused, "{name}: {lines:?}");
        assert!(
            lines.iter().all(|line| line.contains("main.mind:5:")),
            "{lines:?}"
        );
    }
}

#[cfg(all(unix, feature = "mlir-build"))]
#[test]
fn the_build_of_the_entry_runs() {
    let dir = tempfile::tempdir().expect("a folder");
    let files = [
        ("help.mind", HELP),
        ("third.mind", THIRD),
        ("main.mind", MAIN),
    ];
    project(dir.path(), &files);
    let program = dir.path().join("program");
    let out = Command::new(env!("CARGO_BIN_EXE_mindc"))
        .args(["build", "--backend", "mlir", "--release", "--emit=binary"])
        .arg(format!("--out={}", program.display()))
        .current_dir(dir.path())
        .output()
        .expect("mindc runs");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ran = Command::new(&program).status().expect("the program runs");
    assert_eq!(ran.code(), Some(11));
}

/// The built-in names that the files `one` and `two` give to a function without `pub`, each with a
/// good call and the name that is no built-in for the control.
const BUILT_IN: [(&str, &str); 5] = [
    ("max", "let t: i64 = max(3, 5);"),
    ("min", "let t: i64 = min(3, 5);"),
    ("print", "let t = print(1);"),
    (
        "sum",
        "let x: tensor<f32[3]> = [1.0, 2.0, 3.0];\n    let t = sum(x);",
    ),
    ("abs", "let t: i64 = abs(0 - 4);"),
];

/// Each of `one.mind` and `two.mind` has a function `name` without `pub`, with other parameters.
fn twins(name: &str) -> [(&'static str, String); 2] {
    let one = format!("fn {name}(a: i64, b: i64, c: i64, d: i64) -> i64 {{\n    return a;\n}}\n");
    let two = format!("fn {name}(a: String, b: i64, c: i64) -> i64 {{\n    return b;\n}}\n");
    [("one.mind", one), ("two.mind", two)]
}

/// A call of a built-in means the built-in, where several files have a function of that name without
/// `pub`: 0.10.8 took it, and one release refused the call as one of these functions. The second
/// check of the file alone hid that in a project, but for a file that calls a neighbour or imports.
#[test]
fn a_built_in_beside_two_functions_without_pub_is_the_built_in() {
    for (name, call) in BUILT_IN {
        let [one, two] = twins(name);
        for (before, more) in [
            ("", ""),
            ("", "help(4) + "),
            ("import help;\n\n", "help(4) + "),
            ("import one;\nimport two;\n\n", ""),
        ] {
            let main =
                format!("{before}fn main() -> i64 {{\n    {call}\n    return {more}0;\n}}\n");
            let files = [
                (one.0, one.1.as_str()),
                (two.0, &two.1),
                ("help.mind", HELP),
                ("main.mind", &main),
            ];
            assert_eq!(check(&files), Vec::<String>::new(), "{main}");
            // A folder with no Mind.toml has no second check.
            let dir = tempfile::tempdir().expect("a folder");
            for (name, text) in files {
                fs::write(dir.path().join(name), text).expect("a source");
            }
            assert_eq!(lines_of(dir.path(), &["."]), Vec::<String>::new(), "{main}");
        }
    }
}

/// The controls: a name that the compiler does not answer stays refused, and so does a real error
/// beside the call of a built-in.
#[test]
fn a_name_that_is_no_built_in_keeps_its_refusal_beside_two_functions_without_pub() {
    for (name, body, wanted) in [
        ("other", "return other(3, 5);", "`other` has no `pub` in"),
        ("max", "return max(3, 5) + nowhere(1);", "`nowhere`"),
    ] {
        let [one, two] = twins(name);
        let main = format!("fn main() -> i64 {{\n    {body}\n}}\n");
        let dir = tempfile::tempdir().expect("a folder");
        for (name, text) in [(one.0, &one.1), (two.0, &two.1), ("main.mind", &main)] {
            fs::write(dir.path().join(name), text).expect("a source");
        }
        let lines = lines_of(dir.path(), &["."]);
        let places: BTreeSet<_> = lines.iter().map(|l| l.split(": error").next()).collect();
        assert_eq!(places.len(), 1, "{lines:?}");
        assert!(lines.iter().any(|line| line.contains(wanted)), "{lines:?}");
    }
}

/// Several programs in a folder with no Mind.toml, each with a `main` and with a function of its own:
/// a call of the one is not read against the parameters of the other, also with one neighbour.
#[test]
fn programs_beside_each_other_are_no_project() {
    for (name, call) in [
        ("max", "max(9.5, 2.5) as i64"),
        ("min", "min(9.5, 2.5) as i64"),
        ("abs", "abs(0.0 - 9.5) as i64"),
    ] {
        for params in ["a: i64, b: i64", "a: i64, b: i64, c: i64", "a: String"] {
            let dir = tempfile::tempdir().expect("a folder");
            let main = format!("fn main() -> i64 {{\n    return {call};\n}}\n");
            fs::write(dir.path().join("main.mind"), &main).expect("a source");
            for neighbour in ["x0.mind", "x1.mind", "x2.mind"] {
                let text = format!(
                    "fn {name}({params}) -> i64 {{\n    return 6;\n}}\n\n\
                     fn main() -> i64 {{\n    return 0;\n}}\n"
                );
                fs::write(dir.path().join(neighbour), text).expect("a source");
                let lines = lines_of(dir.path(), &["."]);
                assert_eq!(lines, Vec::<String>::new(), "{name}({params}) {neighbour}");
            }
        }
    }
}

/// With no project too, a file sees the functions of the files beside it: an error of a call to one
/// keeps its words, and a call of one is no error.
#[test]
fn a_call_to_a_neighbour_keeps_its_answer_with_no_project() {
    for (body, wanted) in [
        ("return help(4) + help(5);", None),
        ("return help(4, 5);", Some("expects 1 argument(s); got 2")),
    ] {
        let dir = tempfile::tempdir().expect("a folder");
        let main = format!("fn main() -> i64 {{\n    {body}\n}}\n");
        for (name, text) in [("help.mind", HELP), ("main.mind", &main)] {
            fs::write(dir.path().join(name), text).expect("a source");
        }
        let lines = lines_of(dir.path(), &["."]);
        match wanted {
            None => assert_eq!(lines, Vec::<String>::new()),
            Some(words) => {
                assert!(!lines.is_empty(), "{body}");
                assert!(lines.iter().all(|l| l.contains(words)), "{lines:?}");
            }
        }
    }
}

/// With no project a file still hears of a fault in a record or an enum of the file beside it, also
/// next to a call of a built-in name that the other file has a function for, and inside of one.
#[test]
fn a_fault_in_a_type_of_a_neighbour_is_said_with_no_project() {
    let types = "struct P {\n    x: i64,\n    y: i64,\n}\n\nenum Color {\n    Red,\n    Green,\n}\n\n\
                 fn max(a: i64, b: i64) -> i64 {\n    return 6;\n}\n";
    let float = "let r: f64 = max(9.5, 2.5);\n    ";
    for (body, wanted) in [
        (
            "let p = P { x: 1, y: 2, z: 3 };\n    return p.x;",
            "has no field `z`",
        ),
        (
            "let p = P { x: 1 };\n    return p.x;",
            "has no value for field `y`",
        ),
        (
            "let c = Color::Red;\n    match c {\n        Color::Red => {\n            return 1;\n        },\n    }",
            "missing variant(s) `Color::Green`",
        ),
        (
            "return max(3, P { x: 1, y: 2, z: 3 }.x);",
            "has no field `z`",
        ),
    ] {
        for before in ["", float] {
            let dir = tempfile::tempdir().expect("a folder");
            let main = format!("fn main() -> i64 {{\n    {before}{body}\n}}\n");
            for (name, text) in [("x1.mind", types), ("main.mind", &main)] {
                fs::write(dir.path().join(name), text).expect("a source");
            }
            let lines = lines_of(dir.path(), &["."]);
            assert_eq!(lines.len(), 1, "{main}{lines:?}");
            assert!(lines[0].contains(wanted), "{main}{lines:?}");
        }
    }
}

/// The same for a function of a std module that the file imports, bare and as a method.
#[test]
fn a_function_of_an_imported_std_module_is_not_the_one_of_a_program_beside_it() {
    let own =
        "fn vec_free(v: i64) -> i64 {\n    return v;\n}\n\nfn main() -> i64 {\n    return 0;\n}\n";
    for call in ["vec_free(v);", "v.free();"] {
        let dir = tempfile::tempdir().expect("a folder");
        let main = format!(
            "import std.vec;\n\nfn main() -> i64 {{\n    let v: Vec = vec_new();\n    {call}\n    return 0;\n}}\n"
        );
        for (name, text) in [
            ("main.mind", main.as_str()),
            ("x0.mind", own),
            ("x1.mind", own),
        ] {
            fs::write(dir.path().join(name), text).expect("a source");
        }
        assert_eq!(lines_of(dir.path(), &["."]), Vec::<String>::new(), "{call}");
    }
}

/// A test run holds the imported files, and an MLIR build takes the function of the one other file:
/// the run refuses the call and gives no second value. Beside a program of its own, beside two such
/// files and with no project the call is the built-in.
#[test]
fn a_test_run_refuses_a_built_in_that_a_build_gives_to_another_file() {
    let own = "fn max(a: i64, b: i64) -> i64 {\n    return 1000;\n}\n";
    let program = format!("{own}\nfn main() -> i64 {{\n    return 0;\n}}\n");
    let text = "#[test]\nfn t() {\n    assert(max(9, 2) == 9);\n}\n";
    let third = format!("import help;\n\n{text}");
    // The import names the function: the run holds the file and takes it.
    let imported = format!("import n0;\n\n{}", text.replace("== 9", "== 1000"));
    for (main, others, project, refused) in [
        (text, vec![own.to_string()], true, true),
        (text, vec![format!("pub {own}")], true, true),
        (&third, vec![own.to_string()], true, true),
        (&imported, vec![own.to_string()], true, false),
        (&imported, vec![format!("pub {own}")], true, false),
        (text, vec![own.to_string(), own.to_string()], true, false),
        (text, vec![program], true, false),
        (text, vec![own.to_string()], false, false),
    ] {
        let dir = tempfile::tempdir().expect("a folder");
        let put = |name: &str, text: &str| fs::write(dir.path().join(name), text).expect("a file");
        if project {
            put("Mind.toml", &MANIFEST.replace("src/main.mind", "main.mind"));
        }
        put("main.mind", main);
        put("help.mind", HELP);
        for (at, other) in others.iter().enumerate() {
            put(&format!("n{at}.mind"), other);
        }
        let mut run = Command::new(env!("CARGO_BIN_EXE_mindc"));
        let out = run.args(["test", "main.mind"]).current_dir(dir.path());
        let out = out.output().expect("mindc runs");
        let said = [out.stdout, out.stderr].concat();
        let said = String::from_utf8_lossy(&said);
        assert_eq!(out.status.success(), !refused, "{main}{others:?}\n{said}");
        let named = said.contains("scope.private_function_name") && said.contains("another name");
        assert_eq!(named, refused, "{main}{others:?}\n{said}");
    }
}
