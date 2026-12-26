// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a map or a set gives back has the key or value type of its declaration: a `u64` or a
//! `usize` one divides, shifts, compares and prints as an unsigned number, in a build and in
//! `mindc test`. Every other one keeps its value.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

/// Each line with the mark `// = N` prints N. `T` stands for the value type.
const VALUES: &str = r#"import std.map;
import std.map as sm;

struct Bag {
    items: map<i64, T>,
}

fn b(x: bool) -> i64 { if x { 1 } else { 0 } }

fn made() -> map<i64, T> {
    let e: map<i64, T> = map_new();
    map_insert(map_insert(e, 1, 0 - 1), 2, 7)
}

fn of_param(w: map<i64, T>) -> i64 {
    (map_get(w, 1) / map_get(w, 2)) as i64
}

fn of_borrow(w: &map<i64, T>) -> i64 {
    (map_value_at(w, 0) >> 1) as i64
}

fn main() -> i64 {
    let e: map<i64, T> = map_new();
    let m = map_insert(map_insert(e, 1, 0 - 1), 2, 7);
    print(b(map_get(m, 1) < map_get(m, 2))); // = 0
    print(b(map_get(m, 1) > 5)); // = 1
    print((map_get(m, 1) / map_get(m, 2)) as i64); // = 2635249153387078802
    print((map_get(m, 1) % map_get(m, 2)) as i64); // = 1
    print((map_get(m, 1) >> 1) as i64); // = 9223372036854775807
    print((map_get(m, 1) / 3) as i64); // = 6148914691236517205
    print((m.get(1) / 3) as i64); // = 6148914691236517205 (build)
    print((m.value_at(0) / 3) as i64); // = 6148914691236517205 (build)
    print((sm.map_value_at(m, 1) / 2) as i64); // = 3
    print(of_param(m)); // = 2635249153387078802
    print(of_borrow(&m)); // = 9223372036854775807
    let g: Bag = Bag { items: m };
    print((map_get(g.items, 1) / 3) as i64); // = 6148914691236517205
    print((map_get(made(), 1) / 3) as i64); // = 6148914691236517205
    print((map_get(map_insert(m, 3, 9), 1) / 3) as i64); // = 6148914691236517205
    let lit: map<i64, T> = {1: 0 - 1}; // (build)
    print((map_get(lit, 1) / 3) as i64); // = 6148914691236517205 (build)
    let bare: Map = m;
    print((map_get(bare, 1) / 3) as i64); // = 6148914691236517205
    let mut later = map_new();
    later = map_insert(m, 3, 9);
    print((map_get(later, 1) / 3) as i64); // = 6148914691236517205
    let words: map<string, T> = {"a": 0 - 1}; // (build)
    print((map_get_str(words, "a") / 3) as i64); // = 6148914691236517205 (build)
    return 0;
}
"#;

/// `T` stands for the key type of the map and the element type of the set.
const KEYS: &str = r#"import std.map;

struct Bag {
    items: set<T>,
}

fn made() -> map<T, i64> {
    let e: map<T, i64> = map_new();
    map_insert(map_insert(e, 0 - 1, 2), 7, 3)
}

fn thirds(k: map<T, i64>) -> i64 {
    let mut sum: i64 = 0;
    for x in k {
        sum = sum + (x / 3) as i64;
    }
    sum
}

fn big(s: set<T>) -> i64 {
    let mut n: i64 = 0;
    for x in s {
        if x > 7 { n = n + 1; }
    }
    n
}

fn main() -> i64 {
    let k = made();
    print((map_key_at(k, 0) / 3) as i64); // = 6148914691236517205
    print((map_key_at(k, 0) >> 1) as i64); // = 9223372036854775807
    print((k.key_at(0) / 3) as i64); // = 6148914691236517205 (build)
    print(map_value_at(k, 0) - 3); // = -1
    print(thirds(k)); // = 6148914691236517207 (build)
    let es: set<T> = map_new();
    let s = map_insert(map_insert(es, 0 - 1, 1), 7, 1);
    print(big(s)); // = 1 (build)
    print((map_key_at(s, 0) / 3) as i64); // = 6148914691236517205
    let mut more = s;
    more = map_insert(more, 5, 1);
    let g: Bag = Bag { items: more };
    print((map_key_at(g.items, 0) / 3) as i64); // = 6148914691236517205
    print(big(g.items)); // = 1 (build)
    return 0;
}
"#;

/// Keys and values that are not of an unsigned 64-bit type.
const OTHER: &str = r#"import std.map;

fn main() -> i64 {
    let es: map<i64, i64> = map_new();
    let s = map_insert(es, 0 - 9, 0 - 9);
    print(map_get(s, 0 - 9) / 2); // = -4
    print(map_key_at(s, 0) >> 1); // = -5
    print(map_value_at(s, 0)); // = -9
    let e32: map<i64, u32> = map_new();
    let u = map_insert(e32, 1, 4294967295);
    print(map_get(u, 1) / 3); // = 1431655765
    print(map_get(u, 1) + map_get(u, 1)); // = 4294967294
    print((map_get(u, 1) as i64) + map_get(u, 1)); // = 8589934590
    let ek: map<u64, i64> = map_new();
    let k = map_insert(ek, 5, 0 - 9);
    print(map_get(k, 5) / 2); // = -4
    print(k.get(5)); // = -9 (build)
    let ev: map<i64, u64> = map_new();
    let v = map_insert(ev, 0 - 9, 8);
    print(map_key_at(v, 0) / 2); // = -4
    print(map_get(v, 0 - 9) / 2); // = 4
    print(map_get(v, 1) + 1); // = 1
    return 0;
}
"#;

/// A function of the program with the same name is another function.
const OWN: &str = r#"import std.map;

fn map_get(m: map<i64, u64>, key: i64) -> i64 { return 0 - 9 + key; }

fn map_small(m: Map) -> u8 { 200 as u8 }

fn main() -> i64 {
    let e: map<i64, u64> = map_new();
    print(map_get(map_insert(e, 0, 5), 0) / 2); // = -4
    let w = map_insert(e, 0, 5);
    print((w.small() + w.small()) as i64); // = 144 (build)
    return 0;
}
"#;

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("map_value_{name}"));
    let path = dir.join(format!("{name}.mind"));
    std::fs::write(&path, source).expect("test program");
    path
}

/// Run `mindc`, which has to succeed, and give what it says.
fn mindc(args: &[&str], path: &Path) -> String {
    let mut command = Command::new(common::require_mindc());
    let out = command.args(args).arg(path).output().expect("run mindc");
    let said = String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned();
    assert!(out.status.success(), "{said}");
    said
}

fn marked(line: &str) -> Option<(&str, &str)> {
    let (code, want) = line.split_once("// = ")?;
    let of = code.trim().strip_prefix("print(")?.strip_suffix(");")?;
    Some((of, want.split(' ').next()?))
}

/// The numbers that `source` prints in a build, and the same ones asserted by `mindc test`.
fn both_engines(name: &str, source: &str) {
    let want: Vec<&str> = source.lines().filter_map(marked).map(|(_, v)| v).collect();
    assert!(!want.is_empty());
    let path = write(name, source);
    let bin = path.with_extension("bin");
    let out = format!("--out={}", bin.display());
    let build = ["build", "--backend", "mlir", "--emit=binary", "--no-cache"];
    mindc(&[&build[..], &[out.as_str()]].concat(), &path);
    let ran = Command::new(&bin).output().expect("run the program");
    let got = String::from_utf8_lossy(&ran.stdout);
    assert_eq!(got.split_whitespace().collect::<Vec<_>>(), want, "build");
    // The body of `main`, each `print` as an assertion of its value.
    let as_test = source
        .lines()
        .map(|line| match marked(line) {
            // `mindc test` runs no method of a map, no map literal and no loop over a map.
            _ if line.ends_with("(build)") => String::new(),
            Some((of, want)) => format!("    assert(({of}) == {want});"),
            None => line.replace("fn main() -> i64 {", "#[test]\nfn values() {"),
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace("    return 0;\n}", "}");
    let text = mindc(&["test"], &write(&format!("{name}_test"), &as_test));
    assert!(text.contains("1 passed"), "test: {text}");
}

#[test]
fn a_u64_value_key_and_element_are_unsigned() {
    both_engines("u64_value", &VALUES.replace('T', "u64"));
    both_engines("u64_key", &KEYS.replace('T', "u64"));
}

#[test]
fn a_usize_value_key_and_element_are_unsigned() {
    both_engines("usize_value", &VALUES.replace('T', "usize"));
    both_engines("usize_key", &KEYS.replace('T', "usize"));
}

/// A shared library of one file is emitted without the module table of a project.
#[test]
fn an_exported_function_reads_the_same_value() {
    let source = "import std.map;\n\npub fn third() -> i64 {\n    let e: map<i64, u64> = map_new();\n    let m = map_insert(e, 1, 0 - 1);\n    let w: map<string, u64> = {\"a\": 0 - 1};\n    (map_get(m, 1) / 3 + m.value_at(0) / 3 + w.get(\"a\") / 3) as i64\n}\n";
    let path = write("shared", source);
    let library = path.with_extension("so");
    let emit = format!("--emit-shared={}", library.display());
    mindc(&[emit.as_str()], &path);
    // SAFETY: the library is the one built above; `third` takes nothing and gives an `i64`.
    let value = unsafe {
        let loaded = libloading::Library::new(&library).expect("load the library");
        let third: libloading::Symbol<unsafe extern "C" fn() -> i64> =
            loaded.get(b"third").expect("the export");
        third()
    };
    assert_eq!(value, -1); // three thirds of all ones
}

#[test]
fn every_other_key_and_value_keeps_its_value() {
    both_engines("other", OTHER);
    both_engines("own", OWN);
}
