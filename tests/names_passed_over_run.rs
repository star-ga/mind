// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call that means a function of std or of the language, beside a function of that name without
//! `pub` in another file. An MLIR build of 0.10.8 took the one of the program, so the program
//! prints another number now, and `mindc check` names both.
//!
//! Mutants, each one turns its test red: `passed_over::text` that gives nothing, that asks for no
//! `pub`, or that asks for no function of the program.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, once, silent};

const CODE: &str = "private_item";
const FLOOR: &str = "import a;\nimport std.detmath;\nfn main() -> i64 { let r: f64 = floor(2.5); \
     print(r as i64); return 0; }\n";

fn floor(word: &str) -> String {
    format!(
        "{word}fn floor(p0: f64) -> f64 {{ return 1000.0; }}\npub fn g() -> i64 {{ return 1; }}\n"
    )
}

#[test]
fn a_function_of_std_that_a_call_means_is_named() {
    let own = floor("");
    let files: Files = &[("a", &own)];
    let said = "`floor` is the function of `std.detmath` here, and not the one of `a`";
    gives("passed_std", FLOOR, files, "2");
    once("passed_std", FLOOR, files, CODE, said);
    // The function of std takes an address, so the call would read a wrong one: no build of it.
    let main = "import a;\nimport std.json;\nfn main() -> i64 { print(jv_n_exp(5)); return 0; }\n";
    let own = "fn jv_n_exp(p0: i64) -> i64 { return 1000; }\npub fn g() -> i64 { return 1; }\n";
    let said = "`jv_n_exp` is the function of `std.json` here, and not the one of `a`";
    once("passed_address", main, &[("a", own)], CODE, said);
}

#[test]
fn a_function_of_the_language_that_a_call_means_is_named() {
    let own = "export { k }\nfn max(a: i64, b: i64) -> i64 { return 1000; }\n\
               fn k() -> i64 { return max(1, 2); }\n";
    let main = "import a;\nfn main() -> i64 { print(max(9, 2)); print(k()); return 0; }\n";
    let said = "`max` is the function of the language here, and not the one of `a`";
    once("passed_language", main, &[("a", own)], CODE, said);
}

#[test]
fn a_call_with_one_meaning_has_no_word() {
    // Std has `exists` in 0.10.8 too, so the call always meant that one.
    let main = "import a;\nimport std.fs;\nfn main() -> i64 { print(exists(\"x\")); return 0; }\n";
    let own = "fn exists(n: i64) -> i64 { return n + 40; }\npub fn g() -> i64 { return 1; }\n";
    silent("passed_old", main, &[("a", own)], CODE);
    let alone: Files = &[("a", "pub fn g() -> i64 { return 1; }\n")];
    silent("passed_none", FLOOR, alone, CODE);
    let shown = floor("pub ");
    let main =
        "import a;\nfn main() -> i64 { let r: f64 = a.floor(2.5); print(r as i64); return 0; }\n";
    gives("passed_pub", main, &[("a", &shown)], "1000");
    silent("passed_pub", main, &[("a", &shown)], CODE);
    // Another file gives the function with `pub`, and the call means that one.
    let main =
        "import a;\nimport b;\nfn main() -> i64 { print(max(9, 2)); print(k()); return 0; }\n";
    let left = "export { k }\nfn max(a: i64, b: i64) -> i64 { return 1000; }\n\
                fn k() -> i64 { return max(1, 2); }\n";
    let given = "pub fn max(a: i64, b: i64) -> i64 { return 2000; }\n";
    let files: Files = &[("a", left), ("b", given)];
    gives("passed_given", main, files, "2000 1000");
    silent("passed_given", main, files, CODE);
    // The file has the function itself.
    let own = floor("");
    let near = format!("fn floor(p0: f64) -> f64 {{ return 7.0; }}\n{FLOOR}");
    silent("passed_near", &near, &[("a", &own)], CODE);
}
