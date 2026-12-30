// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::cell::Cell;
use std::fs;
use std::path::Path;

use super::{OneRun, read, source};

thread_local! {
    /// How many texts this thread really parsed here.
    pub(super) static MADE: Cell<usize> = const { Cell::new(0) };
}

fn made(ask: impl FnOnce()) -> usize {
    let before = MADE.get();
    ask();
    MADE.get() - before
}

// Mutants: the text is not compared; the store lives on after its run.
#[test]
fn a_file_is_parsed_again_only_when_its_bytes_change() {
    let folder = tempfile::tempdir().expect("a folder");
    let path = folder.path().join("a.mind");
    let names = |path: &Path| {
        let found = read(path).expect("it reads");
        let module = found.parsed.module.clone().expect("it parses");
        (module, found.parsed.imports.clone())
    };
    fs::write(&path, "import one;\nfn f() -> i64 { return 1; }").expect("write");
    let run = OneRun::open();
    let first = names(&path);
    assert_eq!(first.1, ["one"]);
    assert_eq!(made(|| assert!(first.0.is(&names(&path).0))), 0);
    // The same number of bytes: only the bytes tell.
    fs::write(&path, "import two;\nfn f() -> i64 { return 1; }").expect("write");
    assert_eq!(made(|| assert_eq!(names(&path).1, ["two"])), 1);
    fs::write(&path, "fn f( {").expect("write");
    assert_eq!(
        made(|| assert!(read(&path).unwrap().parsed.module.is_none())),
        1
    );
    fs::remove_file(&path).expect("remove");
    assert!(read(&path).is_err());
    drop(run);
    let text = "fn g() -> i64 { return 2; }";
    assert_eq!(
        made(|| for _ in 0..2 {
            source(&path, text);
        }),
        2
    );
}

/// A parse under an installed module path may read its names by it: it is never kept or given.
#[cfg(feature = "cross-module-imports")]
#[test]
fn a_parse_under_an_installed_scope_is_its_own() {
    let _run = OneRun::open();
    let path = Path::new("a.mind");
    let text = "fn g() -> i64 { return 2; }";
    let ask = || drop(source(path, text));
    let under = || {
        let _name = crate::qualified_enums::ModuleGuard::install("crate.a");
        made(ask)
    };
    assert_eq!([under(), made(ask), under(), made(ask)], [1, 1, 1, 0]);
}
