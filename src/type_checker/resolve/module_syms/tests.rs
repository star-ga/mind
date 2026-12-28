// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

use std::cell::Cell;

use crate::type_checker::{TypeEnv, check_module_types};

thread_local! {
    /// How often the names of a module were collected.
    pub(super) static MADE: Cell<usize> = const { Cell::new(0) };
}

/// How often the check of a program with `functions` functions collects the names of the module.
fn collected(functions: usize) -> usize {
    let one = |n| format!("const C{n}: i64 = {n};\nfn go{n}(a: i64) -> i64 {{\n    a + C{n}\n}}\n");
    let source: String = (0..functions).map(one).collect();
    let module = crate::parser::parse(&source).expect("the program parses");
    let before = MADE.get();
    let found = check_module_types(&module, &source, &TypeEnv::default());
    assert!(found.is_empty(), "{found:?}");
    MADE.get() - before
}

/// The names are those of the module: each function reads the same ones.
// Mutant: `Bodies::resolve` makes the names itself.
#[test]
fn the_names_of_a_module_are_collected_once_for_all_its_functions() {
    assert_eq!((collected(1), collected(40)), (1, 1));
}

/// A constant between two functions is a name for the second one, and an unknown name stays one.
#[test]
fn a_function_sees_the_names_of_the_whole_module() {
    let source = "fn f() -> i64 {\n    g() + LATE\n}\nconst LATE: i64 = 2;\n\
                  fn g() -> i64 {\n    LATE + missing\n}\n";
    let module = crate::parser::parse(source).expect("the program parses");
    let found = check_module_types(&module, source, &TypeEnv::default());
    let texts: Vec<_> = found.iter().map(|d| d.message.as_str()).collect();
    assert_eq!(texts, ["unknown identifier `missing`"]);
}
