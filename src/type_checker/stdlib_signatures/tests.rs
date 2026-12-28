// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::cell::Cell;

use super::*;
use crate::type_checker::{TypeEnv, check_module_types};

thread_local! {
    /// How often the table of a set of std modules was made.
    pub(super) static MADE: Cell<usize> = const { Cell::new(0) };
}

/// Check and lower `source`; the answer is how often a table was made.
fn compile(source: &str) -> usize {
    let before = MADE.get();
    let module = crate::parser::parse(source).expect("the program parses");
    let found = check_module_types(&module, source, &TypeEnv::default());
    assert!(found.is_empty(), "{found:?}");
    crate::eval::lower_to_ir(&module).expect("the program lowers");
    MADE.get() - before
}

/// Many passes ask what std gives, and many programs import the same modules.
// Mutant: a table for each pass, a table for each program.
#[test]
fn the_functions_of_std_are_collected_once_for_a_set_of_imports() {
    let program = |n: i64| {
        format!(
            "struct P {{\n    x: i64,\n}}\nfn f(p: P) -> i64 {{\n    let v = vec_new();\n    \
             return p.x + vec_len(v) + {n};\n}}\n"
        )
    };
    let with = |import: &str, n: i64| compile(&format!("{import}\n{}", program(n)));
    assert_eq!(compile(&program(1)), 1, "one program");
    assert_eq!(
        compile(&program(2)),
        0,
        "the next program with the same modules"
    );
    assert_eq!(with("import std.keccak;", 3), 1, "another set of modules");
    assert_eq!(with("import std.keccak;", 4), 0, "the same set again");
    assert_eq!(compile(&program(5)), 0, "the first set again");
}

/// The table is what a walk of the modules gives, and no bundled module declares a name twice.
#[test]
fn a_name_of_the_bundled_std_has_one_place() {
    let all: BTreeSet<&'static str> = STDLIB_MIND_SOURCES.iter().map(|(path, _)| *path).collect();
    let table = std_fns(all.clone());
    let mut walked = 0;
    for found in std_fn_signatures(all) {
        let known = table[found.0.as_str()];
        assert!(
            std::ptr::eq(known.first, found) && std::ptr::eq(known.last, found),
            "{found:?}"
        );
        walked += 1;
    }
    assert!(
        walked > 1000 && walked == table.len(),
        "{walked} functions of std"
    );
}

/// The signatures read without the bodies are those of the parsed module.
#[cfg(feature = "cross-module-imports")]
#[test]
fn the_signatures_of_std_without_bodies_are_those_of_the_parse() {
    let mut compared = 0;
    for (index, (path, source)) in STDLIB_MIND_SOURCES.iter().enumerate() {
        let module = crate::parser::parse(source).expect("a module of std parses");
        let exports = crate::project::module_table::collect_module_exports(path, &module);
        let parsed: Vec<StdSignature> = exports
            .exported_fns
            .into_iter()
            .map(|f| (f.name, f.param_types, f.ret_type))
            .collect();
        assert_eq!(module_signatures(index, path), parsed, "{path}");
        compared += parsed.len();
    }
    assert!(compared > 1000, "{compared} signatures compared");
}
