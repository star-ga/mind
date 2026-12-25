// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function of the program that has the name of a runtime or std function is another function.
//!
//! `[3, 4, 5]` calls `vec_push` of the runtime library, `string_slice` calls its `string_new`,
//! and `std.hkdf` calls `sha256` of `std.sha256`. A program that defines a function of such a
//! name got those calls too, and its result was wrong without a message. Each call now reaches the
//! function it means (`src/project/link_names.rs`).
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test own_function_names_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::process::{Command, Output};

use common::legs;

const T: &str = "own_function_names_run";

const HKDF: &str = "pub fn main() -> i64 {
    let k: i64 = __mind_alloc(32);
    let m: i64 = __mind_alloc(8);
    let mut i: i64 = 0;
    while i < 32 {
        __mind_store_i8(k + i, 1);
        i = i + 1;
    }
    i = 0;
    while i < 8 {
        __mind_store_i8(m + i, 7);
        i = i + 1;
    }
    let a: i64 = __mind_alloc(32);
    hkdf.hmac_sha256(k, 32, m, 8, a);
    return (__mind_load_i8(a) & 255) + OWN;
}
";

/// Build each program of `table`, run it, and report every exit status that is not the wanted one.
fn all_exit_as_wanted(table: &[(&str, &str, i32)]) {
    let mut wrong = Vec::new();
    for (case, source, want) in table {
        match legs::mlir_exit(T, case, source) {
            Some(status) if status != *want => wrong.push(format!("{case}: {status}, not {want}")),
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Programs whose own function has the name of a runtime function that other code calls.
const OWN: &[(&str, &str, i32)] = &[
    (
        "a_list_literal_and_an_own_vec_push",
        "fn vec_push(v: i64, x: i64) -> i64 {
    return v;
}
fn main() -> i64 {
    let xs: array<i64> = [3, 4, 5];
    let mut s: i64 = 0;
    for x in xs {
        s = s + x;
    }
    return s * 10 + vec_push(5, 1);
}
",
        125,
    ),
    (
        "a_pub_vec_push",
        "pub fn vec_push(v: i64, x: i64) -> i64 {
    return v;
}
fn main() -> i64 {
    let xs: array<i64> = [3, 4, 5];
    return xs[1] * 10 + xs.len + vec_push(5, 1);
}
",
        48,
    ),
    (
        "a_for_loop_and_own_vec_len_and_vec_get",
        "fn vec_len(v: i64) -> i64 { 1 }
fn vec_get(v: i64, i: i64) -> i64 { 99 }
fn main() -> i64 {
    let a: array<i64> = [1, 2, 3];
    let mut s: i64 = 0;
    for x in a { s = s + x; }
    return s;
}
",
        6,
    ),
    (
        "a_map_and_own_map_functions",
        "fn map_insert(m: i64, k: i64, v: i64) -> i64 { 7 }
fn map_get(m: i64, k: i64) -> i64 { 8 }
fn main() -> i64 {
    let m: map<i64, i64> = {1: 20, 2: 30};
    return m.get(2) + map_get(0, 0) + map_insert(0, 0, 0);
}
",
        45,
    ),
    (
        "a_string_method_and_an_own_string_len",
        "fn string_len(s: i64) -> i64 { 50 }
fn main() -> i64 {
    let s: string = \"abc\";
    return s.len() + string_len(0);
}
",
        53,
    ),
    (
        "the_runtime_string_slice_and_an_own_string_new",
        "fn string_new() -> string {
    return \"xyz\";
}
fn main() -> i64 {
    let e: string = string_slice(\"abc\", 2, 2);
    return string_len(e) + 10;
}
",
        10,
    ),
];

/// Right programs beside them: no clash, or the runtime functions called by their names.
const STAYS: &[(&str, &str, i32)] = &[
    (
        "another_name",
        "fn push(v: i64, x: i64) -> i64 {
    return v;
}
fn main() -> i64 {
    let xs: array<i64> = [3, 4, 5];
    return xs[1] * 10 + xs.len + push(5, 1);
}
",
        48,
    ),
    (
        "an_own_vec_push_and_no_list",
        "fn vec_push(v: i64, x: i64) -> i64 {
    return v + x;
}
fn main() -> i64 {
    return vec_push(5, 1);
}
",
        6,
    ),
    (
        "written_calls_of_the_runtime",
        "import std.vec;
fn main() -> i64 {
    let v = vec_push(vec_push(vec_new(), 4), 5);
    let xs: array<i64> = [6];
    return vec_get(v, 0) * 10 + vec_len(v) + xs[0];
}
",
        48,
    ),
];

#[test]
fn an_inserted_call_reaches_the_runtime_function() {
    all_exit_as_wanted(OWN);
}

#[test]
fn the_programs_beside_it_keep_their_value() {
    all_exit_as_wanted(STAYS);
}

#[test]
fn a_std_module_calls_the_function_of_std() {
    // The first byte of the HMAC is 64. With the program's `sha256` it was 0.
    let own = format!(
        "import std.hkdf;\npub fn sha256(x: i64) -> i64 {{\n    return x * 2;\n}}\n{}",
        HKDF.replace("OWN", "sha256(3)")
    );
    let none = format!("import std.hkdf;\n{}", HKDF.replace("OWN", "6"));
    all_exit_as_wanted(&[
        ("an_own_pub_sha256", own.as_str(), 70),
        ("no_own_sha256", none.as_str(), 70),
    ]);
}

/// A struct of the program beside a std struct of the same name with other fields: a value of
/// each has its own layout.
#[test]
fn a_std_struct_keeps_its_fields_beside_one_of_the_program() {
    // `tui_box_new(row, col, width, height)`: the four digits are width, row, width, width.
    let source = "import std.tui;
struct Box {
    width: i64,
    height: i64,
    row: i64,
    col: i64,
}
fn main() -> i64 {
    let b = tui.tui_box_new(2, 3, 4, 1);
    let c = Box { width: 7, height: 8, row: 1, col: 1 };
    let std_part: i64 = b.width * 100 + b.row * 10 + tui.tui_box_width(b);
    if std_part != 424 {
        return 1;
    }
    return c.width * 10 + c.col;
}
";
    all_exit_as_wanted(&[("an_own_struct_box", source, 71)]);
}

/// Build the project `files` (`main.mind` first) as an executable.
fn build(case: &str, files: &[(&str, &str)]) -> (std::path::PathBuf, Output) {
    let root = common::scratch_dir(T).join(case);
    std::fs::create_dir_all(root.join("src")).expect("create the source folder");
    let manifest = "[package]\nname = \"own\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"src/main.mind\"\noutput = \"own\"\n\n[targets.cpu]\nbackend = \"cpu\"\n";
    std::fs::write(root.join("Mind.toml"), manifest).expect("write Mind.toml");
    for (name, text) in files {
        std::fs::write(root.join("src").join(name), text).expect("write a source");
    }
    let artifact = root.join("own.out");
    let _ = std::fs::remove_file(&artifact);
    let out = Command::new(common::mindc_bin())
        .current_dir(&root)
        .args(["build", "--backend", "mlir", "--no-cache"])
        .args(["--emit", "binary", "--out"])
        .arg(&artifact)
        .output()
        .expect("run mindc build");
    (artifact, out)
}

const PILE: &str = "pub fn vec_push(v: i64, x: i64) -> i64 {
    return v * 2 + x;
}
";

#[test]
fn a_function_of_another_module_keeps_its_callers() {
    let imports_it = "import pile;
fn main() -> i64 {
    let xs: array<i64> = [3, 4];
    return xs[1] * 10 + pile.vec_push(3, 1);
}
";
    let between = "import mid;
fn main() -> i64 {
    let v: i64 = vec_push(vec_new(), 5);
    return vec_get(v, 0) + mid.twice(20);
}
";
    let mid = "import pile;
pub fn twice(x: i64) -> i64 {
    return pile.vec_push(x, 0);
}
";
    let table: [(&str, &[(&str, &str)], i32); 2] = [
        (
            "the_module_that_imports_it",
            &[("main.mind", imports_it), ("pile.mind", PILE)],
            47,
        ),
        (
            "a_module_that_does_not_import_it",
            &[
                ("main.mind", between),
                ("mid.mind", mid),
                ("pile.mind", PILE),
            ],
            45,
        ),
    ];
    for (case, files, want) in table {
        let (exe, out) = build(case, files);
        if !common::gate::compiled(T, &out) {
            return;
        }
        let run = Command::new(&exe).output().expect("run the executable");
        assert_eq!(run.status.code(), Some(want), "{case}");
    }
}
