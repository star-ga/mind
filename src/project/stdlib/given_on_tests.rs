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
    // `main`, `m1`, `m2`: the first file is the root.
    let path = |at: usize| match at {
        0 => "crate".to_string(),
        _ => format!("crate.m{at}"),
    };
    let files: Vec<Module> = files.iter().map(|text| parse(text)).collect();
    let files = files.iter().enumerate();
    let files: Vec<File> = files.map(|(at, file)| (path(at), file)).collect();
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
        "import m1;\nfn main() -> i64 { return far(); }",
    );
    assert_eq!(join(&[call, import]), ["std.b"]);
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
    // A function of the program that an import gives: with `pub`, by a list, given on, or as an item.
    let main =
        |import: &str| format!("import std.a;\n{import}\nfn main() -> i64 {{ return far(); }}");
    let (shown, private) = (
        "pub fn far() -> i64 { return 9; }",
        "fn far() -> i64 { return 9; }",
    );
    let listed = format!("export {{ far }}\n{private}");
    for (import, one, two) in [
        ("import m1;", shown, ""),
        ("import m1;", &listed, ""),
        ("import m1;", "pub import m2;", shown),
        ("use m1.far;", private, ""),
    ] {
        assert!(
            join(&[&main(import), one, two]).is_empty(),
            "{import} {one}"
        );
    }
    assert!(
        join(&[
            &main("import m1;").replace("return far", "return m1.far"),
            shown
        ])
        .is_empty()
    );
}

/// Neither a function without `pub` of another file nor one that no import gives hides one of std.
#[test]
fn a_function_that_the_file_does_not_see_hides_none() {
    let main = "import std.a;\nimport m1;\nfn main() -> i64 { return far(); }";
    let private = "fn far() -> i64 { return 9; }\npub fn g() -> i64 { return far(); }";
    let shown = "pub fn far() -> i64 { return 9; }";
    assert_eq!(join(&[main, private]), ["std.b"]);
    assert_eq!(
        join(&[&main.replace("import m1;\n", ""), private]),
        ["std.b"]
    );
    assert_eq!(join(&[&main.replace("import m1;\n", ""), shown]), ["std.b"]);
    assert_eq!(join(&[main, "import m2;", shown]), ["std.b"]);
    assert_eq!(
        join(&[
            main,
            &format!("export {{ g }}\n{shown}\nfn g() -> i64 {{ return 1; }}")
        ]),
        ["std.b"]
    );
    // `a.far()` names the module, also beside an own `far`.
    let own = "import std.a;\nfn far() -> i64 { return 9; }\nfn main() -> i64 { return a.far(); }";
    assert_eq!(join(&[own]), ["std.b"]);
}

/// A binding hides a name behind it, and a constant is no function.
#[test]
fn a_binding_hides_a_name_from_its_place_on() {
    for text in [
        "fn main() -> i64 { let far = far(); return far; }",
        "module m { fn f() -> i64 { let far: i64 = 1; return far; } fn g() -> i64 { return far(); } }",
        "const far: i64 = 5;\nfn main() -> i64 { return far(); }",
    ] {
        assert_eq!(
            join(&[&format!("import std.a;\n{text}")]),
            ["std.b"],
            "{text}"
        );
    }
    assert!(
        join(&["import std.a;\nconst far: i64 = 5;\nfn main() -> i64 { return far; }"]).is_empty()
    );
}

/// A std module calls what another one gives on by the module of the code: nothing joins for it.
#[test]
fn no_std_module_leans_on_a_name_that_is_given_on() {
    let mut given = BTreeMap::new();
    for (path, _) in STDLIB_MIND_SOURCES {
        for behind in passes(bundled_module_ast(path).expect(path)) {
            let module = bundled_module_ast(&behind).expect(&behind);
            // A program can leave a module of functions. The parts of std.detmath hold tables too.
            let leaves = functions(module).is_some() || behind.starts_with("std.detmath_");
            assert!(leaves, "{behind} always joins");
            given.extend(module.items.iter().filter_map(|item| match item {
                Node::FnDef(def, _) if def.is_pub => Some((def.name.as_str(), behind.clone())),
                _ => None,
            }));
        }
    }
    for (path, _) in STDLIB_MIND_SOURCES {
        let module = bundled_module_ast(path).expect(path);
        let words = Words::of(module);
        let plain = plain(module);
        for (name, home) in &given {
            let reads = words.read.iter().any(|(_, read)| read == name) && !words.owns(name);
            let asks = reads && !plain.contains(home) && home != path;
            assert!(
                !asks,
                "{path} calls `{name}` of {home} without an import of it"
            );
        }
    }
    // Each module that a compile loads without an import stays in the implicit set.
    assert!(IMPLICIT_STD_MODULES.contains(&"std.fs"));
}
