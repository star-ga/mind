// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mid.g(1)` and `mid.S { .. }` where `mid` imports the module of the name without `pub`: accepted
//! while one declaration of the program can answer, or each other one is an equal struct, else
//! refused with the way to write it. A constant is given on by `pub import` only.
//! Never the name of another module.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir, scratch_src_in};

use std::path::{Path, PathBuf};
use std::process::Command;

const TARGET: &str = "plain_import_name";
const SHAPES: &str = "pub fn g(x: i64) -> i64 {\n    return x * 10\n}\n\n\
     pub fn vec_len(x: i64) -> i64 {\n    return x * 30\n}\n\n\
     pub fn string_push_capacity(n: i64, c: i64) -> i64 {\n    return n * 40 + c\n}\n\n\
     pub fn n8(x: i64) -> u8 {\n    return 200\n}\n\n\
     pub struct S {\n    a: i64,\n    b: i64,\n}\n\n\
     pub fn take(s: S) -> i64 {\n    return s.a * 10 + s.b\n}\n\n\
     pub const K: i64 = 7;\n";
const FAR: &str = "import shapes;\n\npub fn far() -> i64 {\n    return 1\n}\n";
const OTHER: &str = "pub fn g(x: i64) -> i64 {\n    return x + 500\n}\n";
/// A `g` that no other module may call, but the link has one name for both.
const HIDDEN: &str = "export { o }\n\nfn o() -> i64 {\n    return 1\n}\n\n\
     fn g(x: i64) -> i64 {\n    return x + 500\n}\n";
const OWN: &str = "import mid;\n\nfn g(x: i64) -> i64 {\n    return x + 899\n}\n";
const OWN_TYPE: &str = "import mid;\n\nstruct S {\n    b: i64,\n    a: i64,\n}\n";
const TYPE: &str = "pub struct S {\n    b: i64,\n    a: i64,\n}\n";
/// The struct of `shapes` again, and others that a program could take for it.
const TWIN: &str = "pub struct S {\n    a: i64,\n    b: i64,\n}\n";
const TWIN_HIDDEN: &str = "export { o }\n\nfn o() -> i64 {\n    return 1\n}\n\n\
     struct S {\n    a: i64,\n    b: i64,\n}\n";
const WIDTH: &str = "pub struct S {\n    a: i64,\n    b: u8,\n}\n";
const MORE_FIELDS: &str = "pub struct S {\n    a: i64,\n    b: i64,\n    c: i64,\n}\n";
const CHOICE: &str = "pub enum S {\n    A,\n    B,\n}\n";
const PASSED: &str = "pub import shapes;\n\npub fn far() -> i64 {\n    return 1\n}\n";
const LENGTH: &str = "pub fn vec_len(x: i64) -> i64 {\n    return x + 500\n}\n";
/// Takes the handle that the function of std takes.
const SIZED: &str = "pub fn vec_len(v: i64) -> i64 {\n    return 300\n}\n";
const OWN_C: &str = "import mid;\n\nextern \"C\" {\n    fn g(x: i64) -> i64;\n}\n";

/// One program: its name, the value that it prints or `None` for a refusal, the top of `main.mind`,
/// the printed call, the imports of `mid`, and one more file.
type Row<'a> = (
    &'a str,
    Option<&'a str>,
    &'a str,
    &'a str,
    &'a str,
    (&'a str, &'a str),
);

const NO_FILE: (&str, &str) = ("", "");
const ROWS: [Row; 33] = [
    // The one function of the name.
    (
        "alone",
        Some("10"),
        "import mid;",
        "mid.g(1)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "path",
        Some("10"),
        "import mid;",
        "mid::g(1)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "alias",
        Some("10"),
        "import mid as m;",
        "m.g(1)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "nested",
        Some("100"),
        "import mid;",
        "mid.g(mid.g(1))",
        "import shapes;",
        NO_FILE,
    ),
    (
        "item",
        Some("10"),
        "import mid;",
        "mid.g(1)",
        "import shapes.g;",
        NO_FILE,
    ),
    (
        "chain",
        Some("10"),
        "import mid;",
        "mid.g(1)",
        "import far;",
        ("src/far.mind", FAR),
    ),
    (
        "diamond",
        Some("10"),
        "import mid;",
        "mid.g(1)",
        "import shapes;\nimport far;",
        ("src/far.mind", FAR),
    ),
    (
        "own_constant",
        Some("10"),
        "import mid;\n\nconst g: i64 = 3;",
        "mid.g(1)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "narrow",
        Some("144"),
        "import mid;",
        "mid.n8(1) + 200",
        "import shapes;",
        NO_FILE,
    ),
    (
        "std_name",
        Some("30"),
        "import mid;",
        "mid.vec_len(1)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "std_beside",
        Some("30"),
        "import mid;\nimport std.vec;",
        "mid.vec_len(1)",
        "import shapes;",
        NO_FILE,
    ),
    // The argument has the kind that the function of std takes too: it does not tell the two apart.
    (
        "std_kind",
        Some("42"),
        "import mid;",
        "mid.string_push_capacity(1, 2)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "std_kind_beside",
        Some("42"),
        "import mid;\nimport shapes;\nimport std.string;",
        "mid.string_push_capacity(1, 2)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "std_name_imported",
        Some("30"),
        "import mid;\nimport shapes;",
        "mid.vec_len(1)",
        "import shapes;",
        NO_FILE,
    ),
    (
        "std_handle",
        Some("300"),
        "import mid;",
        "mid.vec_len(vec_push(vec_new(), 5))",
        "import sized;",
        ("src/sized.mind", SIZED),
    ),
    (
        "type",
        Some("72"),
        "import mid;",
        "mid.take(mid.S { a: 7, b: 2 })",
        "import shapes;",
        NO_FILE,
    ),
    (
        "std_import",
        Some("5"),
        "import mid;",
        "mid.vec_get(vec_push(vec_new(), 5), 0)",
        "import std.vec;",
        NO_FILE,
    ),
    (
        "other_program",
        Some("10"),
        "import mid;",
        "mid.g(1)",
        "import shapes;",
        ("tests/one.mind", OWN),
    ),
    (
        "pub_import",
        Some("10"),
        "import mid;",
        "mid.g(1)",
        "pub import shapes;",
        NO_FILE,
    ),
    (
        "direct",
        Some("10"),
        "import mid;\nimport shapes;",
        "shapes.g(1)",
        "import shapes;",
        NO_FILE,
    ),
    // Another function could answer.
    ("own", None, OWN, "mid.g(1)", "import shapes;", NO_FILE),
    (
        "own_path",
        None,
        OWN,
        "mid::g(1)",
        "import shapes;",
        NO_FILE,
    ),
    ("own_c", None, OWN_C, "mid.g(1)", "import shapes;", NO_FILE),
    (
        "own_chain",
        None,
        OWN,
        "mid.g(1)",
        "import far;",
        ("src/far.mind", FAR),
    ),
    (
        "third_after",
        None,
        "import mid;\nimport third;",
        "mid.g(1)",
        "import shapes;",
        ("src/third.mind", OTHER),
    ),
    (
        "third_before",
        None,
        "import third;\nimport mid;",
        "mid.g(1)",
        "import shapes;",
        ("src/third.mind", OTHER),
    ),
    (
        "third_hidden",
        None,
        "import mid;\nimport third;",
        "mid.g(1)",
        "import shapes;",
        ("src/third.mind", HIDDEN),
    ),
    (
        "two",
        None,
        "import mid;",
        "mid.g(1)",
        "import shapes;\nimport third;",
        ("src/third.mind", OTHER),
    ),
    (
        "std_both",
        None,
        "import mid;",
        "mid.vec_len(1)",
        "import shapes;\nimport std.vec;",
        NO_FILE,
    ),
    (
        "std_third",
        None,
        "import mid;\nimport third;",
        "mid.vec_len(1)",
        "import std.vec;",
        ("src/third.mind", LENGTH),
    ),
    (
        "own_type",
        None,
        OWN_TYPE,
        "mid.take(mid.S { a: 7, b: 2 })",
        "import shapes;",
        NO_FILE,
    ),
    (
        "third_type",
        None,
        "import mid;\nimport third;",
        "mid.take(mid.S { a: 7, b: 2 })",
        "import shapes;",
        ("src/third.mind", TYPE),
    ),
    (
        "unlinked_type",
        None,
        "import mid;",
        "mid.take(mid.S { a: 7, b: 2 })",
        "import shapes;",
        ("src/third.mind", TYPE),
    ),
];

const TAKE: &str = "mid.take(mid.S { a: 7, b: 2 })";

/// A struct with an equal twin, and a constant that a module gives on.
#[rustfmt::skip]
const MORE: [Row; 12] = [
    ("twin_unlinked", Some("72"), "import mid;", TAKE, "import shapes;", ("src/draft.mind", TWIN)),
    ("twin_linked", Some("72"), "import mid;\nimport third;", TAKE, "import shapes;", ("src/third.mind", TWIN)),
    ("twin_private", Some("72"), "import mid;", TAKE, "import shapes;", ("src/third.mind", TWIN_HIDDEN)),
    ("width_type", None, "import mid;", TAKE, "import shapes;", ("src/third.mind", WIDTH)),
    ("longer_type", None, "import mid;", TAKE, "import shapes;", ("src/third.mind", MORE_FIELDS)),
    ("enum_type", None, "import mid;", TAKE, "import shapes;", ("src/third.mind", CHOICE)),
    ("const", Some("7"), "import mid;", "mid.K", "pub import shapes;", NO_FILE),
    ("const_item", Some("7"), "import mid;", "mid.K", "pub import shapes.K;", NO_FILE),
    ("const_use", Some("7"), "import mid;", "mid.K", "pub use shapes::K;", NO_FILE),
    ("const_sum", Some("8"), "import mid;", "mid.K + 1", "pub import shapes;", NO_FILE),
    ("const_chain", Some("7"), "import mid;", "mid.K", "pub import far;", ("src/far.mind", PASSED)),
    // A plain import gives no constant on; the message names the way.
    ("const_plain", None, "import mid;", "mid.K", "import shapes;", NO_FILE),
];

fn project(name: &str, backend: &str, main: &str, mid: &str, more: (&str, &str)) -> PathBuf {
    let dir = scratch_dir(TARGET).join(name);
    for folder in ["src", "tests"] {
        std::fs::create_dir_all(dir.join(folder)).expect("create the project");
    }
    let manifest = format!(
        "[package]\nname = \"named\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"{backend}\"\n"
    );
    scratch_src_in(&dir, "Mind.toml", &manifest);
    scratch_src_in(&dir, "src/shapes.mind", SHAPES);
    let mid = format!("{mid}\n\npub fn z() -> i64 {{\n    return 1\n}}\n");
    scratch_src_in(&dir, "src/mid.mind", &mid);
    if !more.0.is_empty() {
        scratch_src_in(&dir, more.0, more.1);
    }
    scratch_src_in(&dir, "src/main.mind", main);
    dir
}

/// The status and the text of one command.
fn mindc(dir: &Path, args: &[&str]) -> (Option<i32>, String) {
    let mut command = Command::new(require_mindc());
    let out = command.current_dir(dir).args(args).output();
    let out = out.expect("start mindc");
    let (said, errors) = (out.stdout, out.stderr);
    let text = String::from_utf8_lossy(&said).into_owned() + &String::from_utf8_lossy(&errors);
    (out.status.code(), text)
}

#[test]
fn a_plain_import_gives_the_only_function_of_the_name() {
    let mut failed = Vec::new();
    for (name, want, top, call, mid, more) in ROWS.into_iter().chain(MORE) {
        let main = format!("{top}\n\npub fn main() -> i64 {{\n    print({call});\n    0\n}}\n");
        let way = match name {
            "std_third" => "write `pub import std.vec;` in `mid`",
            _ if name.ends_with("_type") => "answer; import `shapes` and write `shapes.S`",
            _ => "write `pub import shapes;` in `mid`",
        };
        // For these three the check names the call or the name alone; `run` says what to write.
        let checked = match name {
            "two" | "third_hidden" => Some("unsupported call to `g`"),
            "const_plain" => Some("unknown identifier `K`"),
            _ => None,
        };
        let dir = project(name, "mlir", &main, mid, more);
        for args in [&["check", "--no-fmt", "--no-lint"][..], &["run"]] {
            let (status, said) = mindc(&dir, args);
            if gate::is_capability_gap(&said) {
                return gate::skipped(TARGET, "no MLIR tools");
            }
            let right = match want {
                Some(value) => {
                    let printed = args[0] != "run" || said.lines().any(|line| line == value);
                    status == Some(0) && printed
                }
                None => {
                    let said_right = match checked {
                        Some(short) if args[0] == "check" => said.contains(short),
                        _ => said.contains("E2002") && said.contains(way),
                    };
                    status == Some(1) && said_right
                }
            };
            if !right {
                failed.push(format!(
                    "{name}: {args:?}: want {want:?}, got {status:?} {said}"
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The native lane has no call of a module yet: the type check in front of it judges the name.
#[test]
fn the_native_build_judges_the_plain_import() {
    for (name, top, wrong) in [("right", "import mid;", false), ("wrong", OWN, true)] {
        let main = format!("{top}\n\npub fn main() -> i64 {{\n    return mid.g(1)\n}}\n");
        let dir = project(
            &format!("native_{name}"),
            "native",
            &main,
            "import shapes;",
            NO_FILE,
        );
        let (status, said) = mindc(&dir, &["build", "--out", "one"]);
        let judged = said.contains("mid.g") && said.contains("scope.rejected_by_type_check");
        assert_eq!(judged, wrong, "{name}: {status:?} {said}");
        assert!(!wrong || status != Some(0), "{name}: {said}");
    }
}
