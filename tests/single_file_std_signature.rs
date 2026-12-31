// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A std function keeps the types of its source when a neighbour file is imported too.
//!
//! A file compiled alone that imports a neighbour takes the project scope. That scope records
//! the project imports only, so no std function had a signature in it: the call and its
//! declaration got the all-`i64` default. An `f64` gave a text that `mlir-opt` refuses; a
//! `String` or a `u64` result gave a wrong value with no message.
//!
//! Mutants that turn these red, all in `src/project/active_module_table/bare_select.rs`:
//! the std step removed (`declarations_beside_a_neighbour`, `values_beside_a_neighbour`); std
//! modules admitted as if they were imported (`a_project_function_keeps_its_own_types`); the
//! std step widened to every module (`a_source_that_is_not_imported_changes_nothing`); the
//! `extern "C"` condition removed (`an_imported_extern_keeps_its_c_signature`).

#![cfg(all(
    unix,
    feature = "cross-module-imports",
    any(feature = "mlir-lowering", feature = "mlir-build")
))]

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const PLAIN: &str = "pub fn twice(x: i64) -> i64 {\n    return x * 2;\n}\n";

/// A neighbour that imports the std module and calls it.
const USER: &str = "import std.detmath;\n\npub fn quad(n: i64) -> i64 {\n    \
     let v: f64 = pow(2.0, 3.0) + exp(0.0);\n    let z: f64 = canonical_qnan();\n    \
     let mut big: i64 = 0;\n    if z != z {\n        big = 100;\n    }\n    \
     return (v as i64) + 1 + big + n;\n}\n";

/// `entry` calls `pow`, `exp` and `canonical_qnan` with the given qualifier, and `twice`.
fn float_main(imports: &str, q: &str) -> String {
    format!(
        "{imports}\npub fn entry() -> i64 {{\n    let y: f64 = {q}pow(2.0, 3.0) + {q}exp(0.0);\n    \
         let z: f64 = {q}canonical_qnan();\n    let mut big: i64 = 0;\n    if z != z {{\n        \
         big = 100;\n    }}\n    return (y as i64) + 1 + big + twice(21);\n}}\n\n\
         fn main() -> i64 {{\n    return entry();\n}}\n"
    )
}

const FLOAT_DECLS: [(&str, &str); 3] = [
    ("exp", "(f64) -> f64"),
    ("canonical_qnan", "() -> f64"),
    ("pow", "(f64, f64) -> f64"),
];

/// Implicit std modules: a `String` result compared by content and a `u64` result compared
/// without a sign. `entry` returns 111 when both hold.
const VALUES: &str = "import std.json;\nimport helper;\n\npub fn entry() -> i64 {\n    \
     let a: String = string_push_i64(string_new(), 7);\n    \
     let b: String = string_push_i64(string_new(), 7);\n    \
     let mut r: i64 = 0;\n    if a == b {\n        r = r + 100;\n    }\n    \
     let m: u64 = 0 - 1;\n    let v: Value = object_new();\n    \
     let big: u64 = get_u64(v, \"none\", m);\n    if big > 10 {\n        r = r + 10;\n    }\n    \
     if get_u64(v, \"none\", m) > 10 {\n        r = r + 1;\n    }\n    \
     return r + twice(0);\n}\n\nfn main() -> i64 {\n    return entry();\n}\n";

/// A project under a fresh folder: `src/main.mind` and the given neighbours.
fn project(name: &str, main: &str, neighbours: &[(&str, &str)]) -> PathBuf {
    let root = common::scratch_dir("single_file_std_signature").join(name);
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join(".git")).expect("create project boundary");
    fs::create_dir_all(root.join("src")).expect("create src");
    fs::write(
        root.join("Mind.toml"),
        "[package]\nname = \"sig\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\n",
    )
    .expect("write manifest");
    fs::write(root.join("src/main.mind"), main).expect("write entry");
    for (file, text) in neighbours {
        fs::write(root.join("src").join(file), text).expect("write neighbour");
    }
    root
}

fn mindc(root: &Path, args: &[&str]) -> Result<String, String> {
    let out = Command::new(common::mindc_bin())
        .arg("src/main.mind")
        .args(args)
        .current_dir(root)
        .output()
        .expect("spawn mindc");
    if out.status.success() {
        Ok(String::from_utf8(out.stdout).expect("utf-8 output"))
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

/// The `func.func private` lines of the MLIR text, by name: what follows the name.
fn declarations(root: &Path) -> BTreeMap<String, String> {
    let text = mindc(root, &["--emit-mlir"]).expect("--emit-mlir");
    text.lines()
        .filter_map(|l| l.trim().strip_prefix("func.func private @"))
        .filter_map(|l| l.split_once('('))
        .map(|(name, rest)| {
            let types = format!("({rest}");
            let end = types.find(" attributes").unwrap_or(types.len());
            (name.to_string(), types[..end].to_string())
        })
        .collect()
}

fn assert_float_declarations(name: &str, main: &str, neighbours: &[(&str, &str)]) {
    let found = declarations(&project(name, main, neighbours));
    for (function, types) in FLOAT_DECLS {
        let got = found.get(function).map(String::as_str);
        assert_eq!(got, Some(types), "{name}: declaration of `{function}`");
    }
}

#[test]
fn declarations_beside_a_neighbour() {
    let plain: &[(&str, &str)] = &[("helper.mind", PLAIN)];
    let std_first = float_main("import std.detmath;\nimport helper;\n", "");
    assert_float_declarations("std_first", &std_first, plain);
    let helper_first = float_main("import helper;\nimport std.detmath;\n", "");
    assert_float_declarations("helper_first", &helper_first, plain);
    let alias = float_main("import std.detmath as dm;\nimport helper;\n", "dm.");
    assert_float_declarations("alias", &alias, plain);
    let full = float_main("import std.detmath;\nimport helper;\n", "std.detmath.");
    assert_float_declarations("full_path", &full, plain);
    let both = float_main("import std.detmath;\nimport helper;\nimport user;\n", "");
    assert_float_declarations(
        "both",
        &both,
        &[("helper.mind", PLAIN), ("user.mind", USER)],
    );
}

#[test]
fn a_project_function_keeps_its_own_types() {
    // `num_u64` is also a function of the implicit `std.json`, with other types.
    let helper = "pub fn num_u64(x: f64) -> f64 {\n    return x * 2.0;\n}\n";
    let main = "import helper;\n\npub fn entry() -> i64 {\n    let y: f64 = num_u64(1.5);\n    \
         if y > 2.5 {\n        return 1;\n    }\n    return 2;\n}\n\n\
         fn main() -> i64 {\n    return entry();\n}\n";
    let found = declarations(&project("own_types", main, &[("helper.mind", helper)]));
    assert_eq!(
        found.get("num_u64").map(String::as_str),
        Some("(f64) -> f64")
    );
}

#[test]
fn a_source_that_is_not_imported_changes_nothing() {
    let stray = "pub fn absf(x: i64) -> i64 {\n    return x;\n}\n";
    let main = float_main("import std.detmath;\nimport helper;\n", "");
    assert_float_declarations(
        "stray",
        &main,
        &[("helper.mind", PLAIN), ("stray.mind", stray)],
    );
}

#[test]
fn an_imported_extern_keeps_its_c_signature() {
    // `index` is also a function of the implicit `std.json`, with other types.
    let helper = "extern \"C\" {\n    fn index(s: i64, c: i64) -> i64\n}\n\n\
         pub fn twice(x: i64) -> i64 {\n    return x * 2;\n}\n";
    let main = "import helper;\n\npub fn entry() -> i64 {\n    return index(twice(0), 0);\n}\n\n\
         fn main() -> i64 {\n    return 0;\n}\n";
    let root = project("c_name", main, &[("helper.mind", helper)]);
    let text = mindc(&root, &["--emit-mlir"]).expect("--emit-mlir");
    assert!(text.contains("llvm.func @index("), "{text}");
    assert!(!text.contains("func.func private @index"), "{text}");
}

#[cfg(feature = "mlir-build")]
mod run {
    use super::*;

    /// Build the entry as one shared library and call `entry`.
    fn value(name: &str, main: &str, neighbours: &[(&str, &str)]) -> i64 {
        let root = project(name, main, neighbours);
        let library = root.join("out.so");
        let path = library.to_str().expect("utf-8 path");
        mindc(&root, &["--emit-shared", path]).unwrap_or_else(|e| panic!("{name}: {e}"));
        // SAFETY: `entry` of the library just built takes nothing and returns an i64.
        unsafe {
            let loaded = libloading::Library::new(&library).expect("load the library");
            let entry: libloading::Symbol<'_, unsafe extern "C" fn() -> i64> =
                loaded.get(b"entry").expect("resolve entry");
            entry()
        }
    }

    #[test]
    fn values_beside_a_neighbour() {
        // 2^3 + e^0 + 1 = 10, plus 100 for a NaN that is not itself, plus twice(21).
        let main = float_main("import std.detmath;\nimport helper;\n", "");
        assert_eq!(value("float", &main, &[("helper.mind", PLAIN)]), 152);
        // The neighbour imports the std module and the entry does not.
        let through = "import user;\n\npub fn entry() -> i64 {\n    return quad(1);\n}\n\n\
             fn main() -> i64 {\n    return entry();\n}\n";
        assert_eq!(value("through", through, &[("user.mind", USER)]), 111);
        assert_eq!(value("values", VALUES, &[("helper.mind", PLAIN)]), 111);
    }
}
