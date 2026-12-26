// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A written module wins: beside a closure of the same last name, `limits.g` is
//! the name of the module `limits`. A closure is only the bare name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::{gate, require_mindc, scratch_dir, scratch_src_in};

use std::path::PathBuf;
use std::process::{Command, Output};

const TARGET: &str = "closure_qualified_name";
const MANIFEST: &str =
    "[package]\nname = \"named\"\nversion = \"0.1.0\"\n\n[build]\nbackend = \"mlir\"\n";
const LIMITS: &str = "pub const K: i64 = 7;\n\npub struct S {\n    a: i64,\n}\n\n\
     pub fn g(x: i64) -> i64 {\n    return x * 1000\n}\n\n\
     fn hid(x: i64) -> i64 {\n    return x * 1000\n}\n\npub struct N {\n    a: u8,\n}\n\n\
     pub fn n8(x: i64) -> u8 {\n    return 200\n}\n\npub fn i8f(x: i64) -> i8 {\n    return 100\n}\n\n\
     pub fn n16(x: i64) -> u16 {\n    return 65000\n}\n\npub fn nn(x: i64) -> N {\n    return N { a: 200 }\n}\n\n\
     pub fn arr(x: i64) -> [u8; 2] {\n    return [200, 100]\n}\n";
const OTHER: &str = "pub const KB: i64 = 77;\n\npub struct SB {\n    a: i64,\n}\n\n\
     pub enum EB {\n    X,\n    Y(i64),\n}\n\n\
     pub fn only_b(x: i64) -> i64 {\n    return x + 500\n}\n";
/// A module that gives `limits.g` on.
const MID: &str = "export { g, m }\n\nimport limits;\n\n\
     fn m(x: i64) -> i64 {\n    return limits.g(x)\n}\n";
/// A module with an export list: `HK`, `hidden` and `HS` are its own.
const LISTED: &str = "export { shown, SK, LS }\n\nconst SK: i64 = 3;\nconst HK: i64 = 4;\n\n\
     struct LS {\n    a: i64,\n}\n\nstruct HS {\n    a: i64,\n}\n\n\
     fn shown(x: i64) -> i64 {\n    return x + HK\n}\n\n\
     fn hidden(x: i64) -> i64 {\n    return x + 9000\n}\n";
/// A file beside `src`: the check with no path then names each module from the
/// folder of both.
const BESIDE: &str = "fn beside() -> i64 {\n    return 1\n}\n";
const OWN_FILE: &str = "import limits;\n\nfn own(x: i64) -> i64 {\n    return x + 70\n}";

/// A program: the imports, the name of a closure that adds 40, the body of
/// `main` behind it.
struct Case<'a> {
    imports: &'a str,
    closure: &'a str,
    body: &'a str,
}

fn case(closure: &'static str, body: &'static str) -> Case<'static> {
    Case {
        imports: "import limits;",
        closure,
        body,
    }
}

fn with_std(closure: &'static str, body: &'static str) -> Case<'static> {
    Case {
        imports: "import std.vec;",
        closure,
        body,
    }
}

fn missing(closure: &'static str, body: &'static str) -> Case<'static> {
    Case {
        imports: "import nomod;",
        closure,
        body,
    }
}

fn project(name: &str, c: &Case) -> PathBuf {
    let dir = scratch_dir(TARGET).join(name);
    std::fs::create_dir_all(dir.join("src")).expect("create the project");
    scratch_src_in(&dir, "Mind.toml", MANIFEST);
    scratch_src_in(&dir, "src/limits.mind", LIMITS);
    scratch_src_in(&dir, "src/other.mind", OTHER);
    scratch_src_in(&dir, "src/listed.mind", LISTED);
    scratch_src_in(&dir, "src/mid.mind", MID);
    if c.imports.contains("import p.u;") {
        std::fs::create_dir_all(dir.join("src/p")).expect("create the folder p");
        std::fs::create_dir_all(dir.join("src/q")).expect("create the folder q");
        scratch_src_in(
            &dir,
            "src/p/u.mind",
            "fn a1(x: i64) -> i64 {\n    return x + 5\n}\n",
        );
        scratch_src_in(
            &dir,
            "src/q/u.mind",
            "fn b1(x: i64) -> i64 {\n    return x + 6\n}\n",
        );
    }
    scratch_src_in(&dir, "src/open.mind", "const HID: i64 = 9;\n");
    std::fs::create_dir_all(dir.join("tests")).expect("create the folder beside src");
    scratch_src_in(&dir, "tests/beside.mind", BESIDE);
    let closure = match c.closure {
        "" => String::new(),
        name => format!("let {name} = |n; x: i64| -> i64 {{ x + n }};\n"),
    };
    let source = format!(
        "{}\n\npub fn main() -> i64 {{\nlet n: i64 = 40;\n{closure}{}\n0\n}}\n\n\
         #[test]\nfn whole() -> i64 {{\n    return main()\n}}\n",
        c.imports, c.body
    );
    scratch_src_in(&dir, "src/main.mind", &source);
    dir
}

fn mindc(dir: &PathBuf, args: &[&str]) -> (Output, String) {
    let mut cmd = Command::new(require_mindc());
    let out = cmd
        .current_dir(dir)
        .args(args)
        .output()
        .expect("start mindc");
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out, said)
}

/// The codes of the type check of `src/main.mind`, and of the check with no path,
/// which reads every file of the project: both say the same.
fn codes(dir: &PathBuf) -> Vec<String> {
    let of = |args: &[&str]| -> Vec<String> {
        let (_, said) = mindc(dir, args);
        said.lines()
            .filter_map(|l| l.split_once("[type_check::"))
            .map(|(_, code)| code.trim_end_matches(']').to_string())
            .collect()
    };
    let (one, all) = (of(&["check", "src/main.mind"]), of(&["check"]));
    if one == all {
        return one;
    }
    vec![format!("one file {one:?}, no path {all:?}")]
}

#[test]
fn a_written_module_wins_over_the_closure() {
    let cases = [
        ("call", case("g", "print(limits.g(1));"), "1000"),
        ("path", case("g", "print(limits::g(1));"), "1000"),
        ("both", case("g", "print(g(1) + limits.g(1));"), "1041"),
        (
            "after_a_second_binding",
            case("g", "let g: i64 = 2;\nprint(limits.g(g));"),
            "2000",
        ),
        ("nested", case("g", "print(limits.g(g(1)));"), "41000"),
        ("private", case("hid", "print(limits.hid(1));"), "1000"),
        ("constant", case("K", "print(limits.K + K(1));"), "48"),
        (
            "constant_argument",
            Case {
                imports: OWN_FILE,
                closure: "K",
                body: "print(own(limits.K) + K(1));",
            },
            "118",
        ),
        (
            "std_call",
            with_std(
                "vec_len",
                "let v: Vec = vec_push(vec_new(), 5);\nprint(vec.vec_len(v) + vec_len(1));",
            ),
            "42",
        ),
        (
            "call_in_a_closure",
            case(
                "g",
                "let h = |n; x: i64| -> i64 { limits.g(x) + n };\nprint(h(1) + g(0));",
            ),
            "1080",
        ),
        (
            "constant_in_a_closure",
            case(
                "g",
                "let K: i64 = 3;\nlet h = |K; x: i64| -> i64 { limits.K + K + x };\nprint(h(1));",
            ),
            "11",
        ),
    ];
    let mut failed = Vec::new();
    for (name, c, want) in &cases {
        let dir = project(name, c);
        let mut got = codes(&dir);
        // `limits.hid` has no `pub`: a warning in this release.
        got.retain(|code| *name != "private" || code != "private_item");
        if !got.is_empty() {
            failed.push(format!("{name}: the check refuses it: {got:?}"));
            continue;
        }
        let (out, said) = mindc(&dir, &["run"]);
        if gate::is_capability_gap(&said) {
            return gate::skipped(TARGET, "no MLIR tools");
        }
        if !out.status.success() || !said.lines().any(|l| l == *want) {
            failed.push(format!("{name}: want {want}, got {said}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn a_written_module_never_reads_the_closure() {
    let cases = [
        ("value", case("g", "print(limits.g + 1);"), "E2037"),
        ("path_value", case("g", "print(limits::g + 1);"), "E2037"),
        ("bound", case("g", "let z = limits.g;\nprint(z);"), "E2037"),
        (
            "private_value",
            case("hid", "print(limits.hid + 1);"),
            "E2037",
        ),
        (
            "std_value",
            with_std("vec_len", "print(vec.vec_len + 1);"),
            "E2037",
        ),
        ("struct_name", case("S", "print(limits.S + 1);"), "E2002"),
        ("missing_call", missing("g", "print(nomod.g(1));"), "E2002"),
        (
            "missing_value",
            missing("g", "print(nomod.g + 1);"),
            "E2002",
        ),
        ("missing_path", missing("g", "print(nomod::g(1));"), "E2002"),
        // The own file, another import or std has the function, `limits` has not.
        (
            "call_of_the_own_file",
            Case {
                imports: OWN_FILE,
                closure: "own",
                body: "print(limits.own(1));",
            },
            "E2002",
        ),
        (
            "call_of_another_import",
            Case {
                imports: "import limits;\nimport other;",
                closure: "only_b",
                body: "print(limits.only_b(1));",
            },
            "E2002",
        ),
        (
            "call_of_std",
            case("vec_len", "print(limits.vec_len(1));"),
            "E2002",
        ),
        (
            "no_such_call",
            case("nothing", "print(limits.nothing(1));"),
            "E2002",
        ),
        (
            "no_such_value",
            case("nothing", "print(limits.nothing + 1);"),
            "E2002",
        ),
    ];
    let mut failed = Vec::new();
    for (name, c, want) in &cases {
        let dir = project(name, c);
        let got = codes(&dir);
        if got != [*want] {
            failed.push(format!("{name}: check: want {want}, got {got:?}"));
        }
        let (out, said) = mindc(&dir, &["build"]);
        if out.status.code() != Some(1) || !said.contains(want) || said.contains("panicked") {
            failed.push(format!("{name}: build: want {want}, got {said}"));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The programs of the table; the columns are named in the file.
const NAMES: &str = include_str!("fixtures/closure_qualified_name.tsv");

/// A written module gives only what it has and exports, on every route.
#[test]
fn a_written_module_gives_only_its_own_names() {
    let mut failed = Vec::new();
    let rows: Vec<&str> = NAMES.lines().filter(|l| !l.starts_with('#')).collect();
    assert_eq!(rows.len(), 64, "the rows of the table");
    for row in rows {
        let columns: Vec<&str> = row.split('\t').collect();
        let [want, name, items, body] = columns[..] else {
            panic!("a row has four columns: {row}");
        };
        // A value can have the warning beside it that the check gives.
        let (want, warning) = want.split_once(' ').unwrap_or((want, ""));
        let text = format!("import limits;\\nimport other;\\nimport listed;\\n{items}");
        let program = Case {
            imports: &text.replace("\\n", "\n"),
            closure: "",
            body: &body.replace("\\n", "\n"),
        };
        let dir = project(&format!("names_{name}"), &program);
        let refused = want.starts_with('E');
        let got = codes(&dir);
        let code = if refused { want } else { warning };
        if got.join(" ") != code {
            failed.push(format!("{name}: check: want {code:?}, got {got:?}"));
        }
        let routes: [&[&str]; 4] = [
            &["run"],
            &["src/main.mind", "--emit-mlir"],
            &["src/main.mind", "--emit-mic3", "main.mic3"],
            &["test", "src/main.mind"],
        ];
        for args in routes {
            let checked = name.ends_with("_check");
            if checked || (args[0] == "test" && name.ends_with("_build")) {
                continue;
            }
            let (out, said) = mindc(&dir, args);
            if gate::is_capability_gap(&said) {
                return gate::skipped(TARGET, "no MLIR tools");
            }
            // The evaluator has codes of its own for a call, a constant and a function.
            let ran = matches!(args[0], "run" | "test");
            let right = match refused {
                true => {
                    let code = said.contains(want) || (args[0] == "test" && !said.contains(" ok"));
                    !out.status.success() && code && !said.contains("panicked")
                }
                false => out.status.success() && (!ran || said.lines().any(|l| l == want)),
            };
            if !right {
                failed.push(format!("{name}: {args:?}: want {want}, got {said}"));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The native build judges a written name before its lane, which has no call of a module yet.
#[test]
fn the_native_build_judges_the_written_module() {
    for (name, call, wrong) in [
        ("right", "other.f(1)", false),
        ("wrong", "limits.f(1)", true),
    ] {
        let dir = scratch_dir(TARGET).join(format!("native_{name}"));
        std::fs::create_dir_all(dir.join("src")).expect("create the project");
        scratch_src_in(&dir, "Mind.toml", &MANIFEST.replace("mlir", "native"));
        scratch_src_in(
            &dir,
            "src/limits.mind",
            "pub fn g(x: i64) -> i64 {\n    return x\n}\n",
        );
        scratch_src_in(
            &dir,
            "src/other.mind",
            "pub fn f(x: i64) -> i64 {\n    return x\n}\n",
        );
        let source = format!(
            "import limits;\nimport other;\n\npub fn main() -> i64 {{\n    return {call}\n}}\n"
        );
        scratch_src_in(&dir, "src/main.mind", &source);
        let (out, said) = mindc(&dir, &["build", "--out", "one"]);
        let judged = said.contains("limits.f") && said.contains("scope.rejected_by_type_check");
        assert_eq!(judged, wrong, "{name}: {said}");
        assert!(!wrong || !out.status.success(), "{name}: {said}");
    }
}

/// The native back end has no closures and refuses them by its own message.
#[test]
fn the_native_build_refuses_the_closure() {
    let dir = scratch_dir(TARGET).join("native");
    std::fs::create_dir_all(&dir).expect("create the folder");
    let source = "pub fn main() -> i64 {\nlet n: i64 = 40;\n\
                  let g = |n; x: i64| -> i64 { x + n };\ng(1)\n}\n";
    scratch_src_in(&dir, "one.mind", source);
    let (out, said) = mindc(
        &dir,
        &["build", "one.mind", "--backend", "native", "--out", "one"],
    );
    assert!(!out.status.success(), "{said}");
    assert!(
        said.contains("lane.source.closure") && !said.contains("panicked"),
        "{said}"
    );
}
