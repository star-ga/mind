// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A function without `pub` of another file is never the method of a value of std, although it
//! has the name of the function of std: the build and `mindc test` call std. A method of a record
//! of an own `String` stays the program's function on both.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test private_fn_std_method_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, assert_refused};

/// Private functions with the names of std, each with a value that std does not give.
const UTIL: &str = "fn string_get_byte(s: string, i: i64) -> i64 { return 77; }\n\
    fn string_starts_with(s: string, p: string) -> i64 { return 77; }\n\
    fn string_slice(s: string, a: i64, b: i64) -> string { return \"zzzzzzz\"; }\n\
    fn string_trim(s: string) -> string { return \"zzzzzzz\"; }\n\
    pub fn own_byte() -> i64 { let s: string = \"abc\"; return string_get_byte(s, 0); }\n";

#[test]
fn a_private_function_of_another_file_is_not_the_method() {
    let main = "import util;\n\
        fn score() -> i64 {\n\
            let s: string = \"abc\";\n\
            let p: string = \"ab\";\n\
            let t: string = \" ab \";\n\
            let byte: i64 = s.get_byte(0) - 96;\n\
            let head: i64 = s.starts_with(p);\n\
            let cut: string = s.slice(1, 3);\n\
            let trimmed: string = t.trim();\n\
            return byte * 100 + head * 50 + cut.len() * 10 + trimmed.len();\n\
        }";
    let modules: Modules = &[("util", UTIL)];
    assert_both("method_beside_private", main, modules, 172);
}

/// The control: a plain call in the file of the private function means that function.
#[test]
fn a_plain_call_in_its_own_file_means_the_private_function() {
    let main = "import util;\nfn score() -> i64 { return util.own_byte(); }";
    let modules: Modules = &[("util", UTIL)];
    assert_both("plain_private_call", main, modules, 77);
}

/// `len` is a field of the three records of std too: the build reads it, with and without the
/// import of the modules of std.
#[test]
fn a_private_function_of_another_file_is_not_the_length() {
    let util = "fn vec_len(v: Vec) -> i64 { return 77; }\n\
        fn map_len(m: Map) -> i64 { return 77; }\n\
        fn string_len(s: String) -> i64 { return 77; }\n\
        pub fn one() -> i64 { return 1; }\n";
    for (stem, head) in [
        ("length_beside_private", ""),
        (
            "length_beside_private_std",
            "import std.vec;\nimport std.map;\n",
        ),
    ] {
        let main = format!(
            "import util;\n{head}fn score() -> i64 {{\n\
                 let v: Vec = vec_push(vec_push(vec_new(), 8), 9);\n\
                 let m: Map = map_insert(map_new(), util.one(), 5);\n\
                 let s: string = \"abcd\";\n\
                 return v.len() * 100 + m.len() * 10 + s.slice(1, 4).len();\n\
             }}"
        );
        // The receiver of the last `.len()` has no type for the build: refused by name. With the
        // text in a local of a written type the program builds.
        let needles = ["[E6009]", "the type of the receiver is unknown"];
        assert_refused(stem, &main, &[("util", util)], &needles);
        let typed = main.replace("s.slice(1, 4).len();", "t.len();");
        let typed = typed.replace(
            "let s: string = \"abcd\";",
            "let s: string = \"abcd\"; let t: string = s.slice(1, 4);",
        );
        assert_build(&format!("{stem}_typed"), &typed, &[("util", util)], 213);
    }
}

#[test]
fn a_record_of_an_own_string_keeps_its_method() {
    for method in ["len", "size"] {
        let main = format!(
            "struct String {{ a: i64 }}\n\
             fn string_{method}(s: String) -> i64 {{ return 9; }}\n\
             fn score() -> i64 {{ let s = String {{ a: 1 }}; return s.{method}(); }}"
        );
        assert_both(&format!("own_string_{method}"), &main, &[], 9);
    }
}
