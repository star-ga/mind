// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::path::Path;
use std::rc::Rc;

use super::super::{ReadSource, capture_scope};
use super::{Kept, Tables};
use crate::project::module_table::{ModuleExports, ModuleTable};
use crate::project::one_read;
use crate::project::path_deps::SourceRoots;

/// Five modules. `a` and `d` declare one struct and one constant of other values; `b` reads both.
const FILES: [(&str, &str); 5] = [
    (
        "a",
        "pub struct Pair {\n    x: i64,\n}\npub const LIMIT: i64 = 1;\npub fn fa() -> i64 {\n    return LIMIT;\n}\n",
    ),
    (
        "b",
        "import a;\nimport c;\npub fn fb(p: a.Pair) -> i64 {\n    return p.x + a.LIMIT + c.STEP;\n}\n",
    ),
    (
        "c",
        "pub import e;\npub const STEP: i64 = 3;\npub enum Way {\n    Up,\n    Down(i64),\n}\n",
    ),
    (
        "d",
        "import c;\npub struct Pair {\n    x: i64,\n    y: f64,\n}\npub const LIMIT: i64 = 2;\nfn own(w: c.Way) -> i64 {\n    return 0;\n}\n",
    ),
    (
        "e",
        "import std.string;\npub type Name = String;\npub fn fe(n: Name) -> i64 {\n    return string_len(n);\n}\n",
    ),
];

fn tables(entry: &str, files: &[(&str, &str)], kept: Option<&Kept>) -> Rc<Tables> {
    let root = Path::new("/nowhere");
    let read = |(name, text): &(&str, &str)| {
        let path = root.join(format!("{name}.mind"));
        ReadSource::new(&path, one_read::source(&path, text))
    };
    let all: Vec<ReadSource> = files.iter().map(read).collect();
    let is = |source: &&ReadSource| source.path.file_stem().is_some_and(|stem| stem == entry);
    let own = all.iter().find(is).expect("the entry");
    let module = own.module().expect("it parses").clone();
    let others = all.iter().filter(|source| !is(source)).cloned();
    let roots = SourceRoots::new(root, &[]);
    let imports = own.imports().to_vec();
    let scope = capture_scope(
        &own.path,
        &own.source,
        module,
        imports,
        others,
        &roots,
        kept,
    );
    scope.expect("a scope").tables
}

fn all(table: &ModuleTable) -> Vec<(&str, &ModuleExports)> {
    let exports = table.all_modules().into_iter();
    exports
        .map(|module| (module.module_path.as_str(), module))
        .collect()
}

fn assert_same(one: &Tables, other: &Tables, of: &str) {
    assert_eq!(
        all(&one.table),
        all(&other.table),
        "the module table of {of}"
    );
    let [mine, theirs] = [&one.enums, &other.enums].map(|enums| {
        // The modules of the whole project are in the order of the sources: a scope replaces them.
        let mut enums = (**enums).clone();
        enums.string_project = None;
        format!("{enums:#?}")
    });
    assert_eq!(mine, theirs, "the registry of {of}");
    assert_eq!(one.consts, other.consts, "the constants of {of}");
    assert_eq!(one.collisions(), other.collisions(), "the imports of {of}");
}

/// The files of one package share their tables, and these are the ones that each file has alone. A
/// file with a name that another one declares too has its own.
// Mutants: `has_alone` is always true; `are_of` does not compare the trees.
#[test]
fn shared_tables_are_the_ones_of_a_file_alone() {
    let _run = one_read::OneRun::open();
    let kept = Kept::default();
    let shared = tables("b", &FILES, Some(&kept));
    for (entry, _) in FILES {
        let found = tables(entry, &FILES, Some(&kept));
        assert_same(&found, &tables(entry, &FILES, None), entry);
        let own = ["a", "d"].contains(&entry);
        assert_eq!(!Rc::ptr_eq(&found, &shared), own, "{entry}");
    }
    // The same imports: only the tree tells.
    let mut changed = FILES;
    changed[2].1 =
        "pub import e;\npub const STEP: i64 = 4;\npub fn more() -> i64 {\n    return 1;\n}\n";
    let found = tables("b", &changed, Some(&kept));
    assert!(!Rc::ptr_eq(&found, &shared));
    assert_same(&found, &tables("b", &changed, None), "the changed package");
}
