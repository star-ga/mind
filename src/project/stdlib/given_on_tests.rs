// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::collections::BTreeMap;

use super::super::{IMPLICIT_STD_MODULES, STDLIB_MIND_SOURCES, bundled_module_ast};
use super::*;

fn parse(text: &str) -> Module {
    crate::parser::parse(text).expect(text)
}

/// The modules that join `files` in a std of three modules: `a` gives `b` on, and `b` gives `c` on.
fn join(files: &[&str]) -> Vec<String> {
    let texts = [
        (
            "std.a",
            "pub import std.b;\npub fn direct() -> i64 { return 1; }",
        ),
        (
            "std.b",
            "pub import std.c;\npub fn far() -> i64 { return helper(); }\nfn helper() -> i64 { return 2; }",
        ),
        ("std.c", "pub fn last() -> i64 { return 3; }"),
        ("std.d", "pub import std.e;"),
        ("std.e", "pub const SIZE: i64 = 4;"),
    ];
    let std: BTreeMap<&str, Module> = texts.iter().map(|(n, t)| (*n, parse(t))).collect();
    let files: Vec<Module> = files.iter().map(|text| parse(text)).collect();
    let files: Vec<&Module> = files.iter().collect();
    joined(&files, |path| std.get(path)).into_iter().collect()
}

#[test]
fn a_module_joins_by_a_name_that_the_program_uses() {
    let main = |body: &str| format!("import std.a;\nfn main() -> i64 {{ {body} }}");
    assert_eq!(join(&[&main("return far();")]), ["std.b"]);
    assert_eq!(join(&[&main("return a.far();")]), ["std.b"]);
    assert_eq!(join(&[&main("let f = far; return 0;")]), ["std.b"]);
    // Through two modules: the one between is part of the way.
    assert_eq!(join(&[&main("return last();")]), ["std.b", "std.c"]);
    // One file imports, another one uses.
    let (import, call) = (
        "pub import std.a;",
        "import m;\nfn main() -> i64 { return far(); }",
    );
    assert_eq!(join(&[import, call]), ["std.b"]);
    // The use of a constant is not looked for.
    let size = "import std.d;\nfn main() -> i64 { return 0; }";
    assert_eq!(join(&[size]), ["std.e"]);
}

#[test]
fn a_program_without_such_a_use_gets_nothing() {
    for text in [
        "import std.a;\nfn main() -> i64 { return direct(); }",
        "import std.a;\nfn main() -> i64 { return helper(); }",
        "fn main() -> i64 { return far(); }",
        "import std.a;\nfn far() -> i64 { return 9; }\nfn main() -> i64 { return far(); }",
        "import std.a;\nfn main() -> i64 { let far = 9; return far; }",
        "import std.a;\nfn f(far: i64) -> i64 { return far; }",
        "import std.a;\nfn main() -> i64 { let x: i64 = 1; return x.far(); }",
    ] {
        assert!(join(&[text]).is_empty(), "{text}");
    }
    // A name of one file is a name of the program.
    let own = "pub fn far() -> i64 { return 9; }";
    let call = "import std.a;\nimport own;\nfn main() -> i64 { return far(); }";
    assert!(join(&[own, call]).is_empty());
}

/// A std module calls what another one gives on by the module of the code: nothing joins for it.
#[test]
fn no_std_module_leans_on_a_name_that_is_given_on() {
    let mut given = BTreeMap::new();
    for (path, _) in STDLIB_MIND_SOURCES {
        for behind in passes(bundled_module_ast(path).expect(path)) {
            let names = functions(bundled_module_ast(&behind).expect(&behind));
            let names = names.expect("std gives functions on, so that a program can leave them");
            given.extend(names.into_iter().map(|name| (name, behind.clone())));
        }
    }
    for (path, _) in STDLIB_MIND_SOURCES {
        let module = bundled_module_ast(path).expect(path);
        let mut words = Words::default();
        words.add(module);
        let plain = plain(module);
        for (name, home) in &given {
            let asks = words.wants(name) && !plain.contains(home) && home != path;
            assert!(
                !asks,
                "{path} calls `{name}` of {home} without an import of it"
            );
        }
    }
    // Each module that a compile loads without an import stays in the implicit set.
    assert!(IMPLICIT_STD_MODULES.contains(&"std.fs"));
}
