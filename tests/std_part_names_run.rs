// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function that stands in a part of std.detmath keeps the name of std.detmath under `mindc test`:
//! `detmath.log(x)`, `std.detmath.log(x)`, an alias of the module, and the bare name. A function of
//! the program with that name does not answer. Each form in a program of one file and of several.
//!
//! Gate: `cargo test --features "std-surface mlir-build cross-module-imports"
//!                   --test std_part_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, tested};

/// The functions that std.detmath gives on from a part: the name, the arguments, and the parameters
/// of a function of the program with the same type.
const MOVED: &[(&str, &str, &str)] = &[
    ("canonical_qnan", "", ""),
    ("cos", "1.0", "x: f64"),
    ("exp", "1.0", "x: f64"),
    ("log", "1.0", "x: f64"),
    ("pow", "1.0, 1.0", "x: f64, y: f64"),
    ("sin", "1.0", "x: f64"),
];

/// Each way to write a call: the import, and the words in front of the name.
const FORMS: &[(&str, &str, &str)] = &[
    ("word", "import std.detmath;", "detmath."),
    ("path", "import std.detmath;", "std.detmath."),
    ("alias", "import std.detmath as q;", "q."),
    ("bare", "import std.detmath;", ""),
];

const UTIL: Files = &[("util", "pub fn two() -> i64 { return 2; }\n")];

/// The row of the function `name` in the form `form`, beside a function of the program that stops
/// when `own`, with a second file when `files` has one.
fn row(moved: &(&str, &str, &str), form: &(&str, &str, &str), own: bool, files: Files) {
    let ((name, args, params), (form, import, words)) = (moved, form);
    let several = !files.is_empty();
    let own_fn = format!("fn {name}({params}) -> f64 {{ assert 1 == 2; return 0.0; }}\n");
    let main = format!(
        "{import} {}\n{}#[test]\nfn t() {{ let r: f64 = {words}{name}({args}); {} }}\n",
        if several { "import util;" } else { "" },
        if own { &own_fn } else { "" },
        if several { "assert two() == 2;" } else { "" },
    );
    let stem = format!("std_part_{name}_{form}_{own}_{several}");
    tested(&stem, &main, files, 1);
}

#[test]
fn a_function_of_a_part_keeps_the_name_of_its_module() {
    let mut rows = Vec::new();
    for moved in MOVED {
        for form in FORMS {
            // The bare name is the function of the program where it has one.
            let owns: &[bool] = if form.2.is_empty() {
                &[false]
            } else {
                &[false, true]
            };
            for own in owns {
                rows.extend([(moved, form, *own, &[][..]), (moved, form, *own, UTIL)]);
            }
        }
    }
    assert_eq!(rows.len(), 84);
    for few in rows.chunks(6) {
        std::thread::scope(|scope| {
            for (moved, form, own, files) in few {
                scope.spawn(move || row(moved, form, *own, files));
            }
        });
    }
}

/// The call stands in a module that the test imports. A function of the test file with the name does
/// not answer there.
#[test]
fn a_module_of_the_program_reaches_a_part_too() {
    for (name, args, params) in MOVED {
        for (form, import, words) in FORMS {
            for own in [false, true] {
                let own_fn =
                    format!("fn {name}({params}) -> f64 {{ assert 1 == 2; return 0.0; }}\n");
                let main = format!(
                    "import far;\n{}#[test]\nfn t() {{ let r: f64 = far.get(); }}\n",
                    if own { &own_fn } else { "" },
                );
                let far = format!(
                    "{import}\npub fn get() -> f64 {{ let r: f64 = {words}{name}({args}); return r; }}\n"
                );
                let stem = format!("std_part_far_{name}_{form}_{own}");
                tested(&stem, &main, &[("far", &far)], 1);
            }
        }
    }
}

/// A function of the program stands before a part of std: one of the module itself, and one that
/// the module gets from another file.
#[test]
fn a_function_of_the_program_stands_before_a_part() {
    for (name, args, params) in MOVED {
        let of = format!("fn {name}({params}) -> f64 {{ return 7.0; }}\n");
        let far = |imports: &str, own: &str| {
            format!("{imports}\n{own}pub fn get() -> f64 {{ return {name}({args}); }}\n")
        };
        let main = "import far;\n#[test]\nfn t() { assert far.get() == 7.0; }\n";
        let own = far("import std.detmath;", &of);
        tested(&format!("std_part_own_{name}"), main, &[("far", &own)], 1);
        let given = far("import std.detmath;\nimport mine;", "");
        let mine = format!("pub {of}");
        let files = [("far", &*given), ("mine", &*mine)];
        tested(&format!("std_part_mine_{name}"), main, &files, 1);
    }
}
