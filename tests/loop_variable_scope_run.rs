// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A variable with the name of a constant is a new name of its own scope.
//!
//! After the loop, the branch, the arm or the block the constant is the constant again, and the
//! end of a range reads the constant. Every right value is worked out from the source.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test loop_variable_scope_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use common::project_parity::{Modules, assert_both, assert_build};
use scope_rows::{mindc, values};

/// `M` is 49.
const DECLS: &str = "const N: i64 = 7;\nconst M: i64 = N * N;\nconst F: f64 = 2.5;\n\
    const S8: i8 = -7;\nconst U8: u8 = 200;\nconst S16: i16 = -300;\nconst U16: u16 = 60000;\n\
    const S32: i32 = -70000;\nconst U32: u32 = 4000000000;\nconst A: [i64; 3] = [1, 2, 3];\n\
    enum Col { Blue, Red }\nfn red(k: Col) -> i64 { match k { Col::Red => { return 1; } _ => { return 0; } } }\n";

#[test]
fn the_constant_is_back_after_the_loop() {
    values(
        DECLS,
        "
3 7 for N in 0..c { } return N;
3 7 if c > 0 { for N in 0..c { } } return N;
3 7 if c > 5 { for N in 0..c { } } return N;
3 7 if c > 0 { for N in 0..c - 3 { } } return N;
3 7 if c > 0 { for N in 0..=2 { } } return N;
3 7 if c < 0 { return 1; } else { for N in 0..c { } } return N;
3 7 if c > 5 { return 1; } else if c > 0 { for N in 0..c { } } return N;
3 7 if c > 0 { for N in 0..3 { } } else { for N in 0..4 { } } return N;
3 7 if c > 0 { if c > 1 { for N in 0..c { } } } return N;
3 7 { for N in 0..c { } } return N;
3 7 match c { 3 => { for N in 0..c { } } _ => { } } return N;
3 7 if c > 0 { for N in 0..c { } return N; } return 1;
3 7 if c > 0 { for N in 0..9 { if N == c { break; } } } return N;
3 7 if c > 0 { for N in 0..9 { if N == c { continue; } } } return N;
3 3 if c > 0 { for N in 0..9 { if N == c { return N; } } } return N;
20 7 if c > 0 { for N in 0..9 { if N == c { return N; } } } return N;
3 1 if c > 0 { for N in 0..c { } } if N == 7 { return 1; } return 0;
3 7 if c > 0 { for N in 0..c { } } let mut i: i64 = 0; while i < N { i = i + 1; } return i;
// 3 for the loop, 7 for the constant, two times.
3 20 let mut s: i64 = 0; if c > 0 { for N in 0..c { s = s + N; } s = s + N; for N in 0..c { s = s + N; } s = s + N; } return s;
// The inner loop ends, and N is the variable of the outer one: 0 + 1 + 2, then 7.
3 10 let mut s: i64 = 0; if c > 0 { for N in 0..c { for N in 0..c { if N == 1 { continue; } } s = s + N; } } return s + N;
3 12 let xs: array<i64> = [2, c]; let mut s: i64 = 0; if c > 0 { for N in xs { s = s + N; } } return s + N;
3 13 let xs: array<i64> = [1, 2, c]; let mut s: i64 = 0; if c > 0 { for N in 0..3 { s = s + xs[N]; } } return s + N;
// The constant is read in the branch that holds the loop.
3 7 let mut s: i64 = 0; if s == 0 { for N in 0..c { s = s + 1; } return N; } return 0;
3 7 let mut r: i64 = 0; if c > 0 { for N in 0..c { } r = N; } return r;
3 7 let a: i64 = if c > 0 { for N in 0..c { } N } else { 0 }; return a;
3 7 if c > 0 { for N in 0..c { } N } else { 0 }
3 7 let mut s: i64 = 0; if c > 0 { for N in 0..c { } for i in 0..N { s = s + 1; } } return s;
3 7 let mut s: i64 = 0; for N in 0..c { } for N in 0..N { s = s + 1; } return s;
",
    );
}

/// The same holds for a variant of an enum.
#[test]
fn the_variant_is_back_after_the_loop() {
    values(
        DECLS,
        "
3 1 if c > 0 { for Red in 0..c { } } return red(Red);
3 1 if c > 5 { for Red in 0..c { } } return red(Red);
3 0 if c > 0 { for Red in 0..c { } } return red(Blue);
3 3 let mut s: i64 = 0; if c > 0 { for Red in 0..c { s = s + Red; } } return s;
",
    );
    let main = "fn id(n: i64) -> i64 { return n; }\n\
        fn score() -> i64 { if id(1) > 0 { for Red in 0..3 { } } return red(Red) + 4; }\n\
        fn red(k: Col) -> i64 { match k { Col::Red => { return 1; } _ => { return 0; } } }\n\
        enum Col { Blue, Red }";
    // `mindc test` does not know a bare variant above its enum: it says so.
    assert_build("variant_below", main, &[], 5);
}

#[test]
fn the_end_of_the_range_reads_the_constant() {
    values(
        DECLS,
        "
// 0 + 1 + .. + 6, with the constant as the end.
0 21 let mut s: i64 = c; for N in 0..N { s = s + N; } return s;
0 55 let mut s: i64 = c; for N in 0..(N + 4) { s = s + N; } return s;
0 4 let mut s: i64 = c; for N in N..11 { s = s + 1; } return s;
// 7 + 8 + 9.
0 24 let mut s: i64 = c; for N in N..N + 3 { s = s + N; } return s;
0 49 let mut s: i64 = c; for N in 0..M { s = s + 1; } return s;
0 14 let mut s: i64 = c; if c == 0 { for N in 0..N { s = s + 1; } } return s + N;
",
    );
}

/// The type of the constant comes back with it.
#[test]
fn the_constant_keeps_its_type() {
    values(
        DECLS,
        "
3 -7 if c > 0 { for S8 in 0..c { } } return S8 as i64;
3 44 if c > 0 { for U8 in 0..c { } } return (U8 + 100) as i64;
3 -300 if c > 0 { for S16 in 0..c { } } return S16 as i64;
3 60000 if c > 0 { for U16 in 0..c { } } return U16 as i64;
3 -70000 if c > 0 { for S32 in 0..c { } } return S32 as i64;
3 1333333333 if c > 0 { for U32 in 0..c { } } return (U32 / 3) as i64;
// The types differ from that of a counter: no image was built for the next two.
3 1 if c > 0 { for F in 0..c { } } if F * 2.0 == 5.0 { return 1; } return 0;
3 2 if c > 0 { for A in 0..c { } } return A[c - 2];
",
    );
}

/// The other scopes. They were right, and stay so.
#[test]
fn a_let_or_a_pattern_ends_with_its_block() {
    values(
        DECLS,
        "
3 7 if c > 0 { let N: i64 = c; } return N;
3 7 if c > 0 { let mut N: i64 = c; N = N + 1; } return N;
3 7 { let N: i64 = c; } return N;
3 7 let mut i: i64 = 0; while i < c { let mut N: i64 = i; N = N + 1; i = i + 1; } return N;
3 7 let o: Option<i64> = Some(c); match o { Some(N) => { } None => { } } return N;
3 3 let N: i64 = c; return N;
3 3 let N: i64 = c; if c > 0 { for N in 0..2 { } } return N;
",
    );
}

const LIB: &str = "pub const K: i64 = 7;\npub enum Col { Blue, Red }\n\
    pub fn rk() -> i64 { return K; }\n\
    pub fn lp(c: i64) -> i64 { if c > 0 { for K in 0..c { } } return K; }\n";

fn project(name: &str, main: &str, modules: Modules, right: i64) {
    let id = "fn id(n: i64) -> i64 { return n; }\n";
    let (imports, body) = main.split_once('|').expect("imports | body");
    assert_both(name, &format!("{imports}{id}{body}"), modules, right);
}

#[test]
fn an_imported_constant_is_back_after_the_loop() {
    let lib: Modules = &[("lib_a", LIB)];
    for (name, main, right) in [
        (
            "bare",
            "import lib_a;\n|fn score() -> i64 { if id(1) > 5 { for K in 0..3 { } } return K; }",
            7,
        ),
        (
            "named",
            "import lib_a.K;\n|fn score() -> i64 { if id(1) > 0 { for K in 0..3 { } } return K; }",
            7,
        ),
        // (7 - 0) + (7 - 1) + (7 - 2) + 7.
        (
            "qualified",
            "import lib_a;\n|fn score() -> i64 { let mut s: i64 = 0; for K in 0..id(3) { s = s + lib_a.K - K; } return s + lib_a.K; }",
            25,
        ),
        (
            "end",
            "import lib_a;\n|fn score() -> i64 { let mut s: i64 = id(0); for K in 0..K { s = s + 1; } return s; }",
            7,
        ),
        (
            "called",
            "import lib_a;\n|fn score() -> i64 { if id(1) > 0 { for K in 0..3 { } } return lib_a.rk() * 10 + lib_a.lp(3); }",
            77,
        ),
        (
            "below",
            "|fn score() -> i64 { if id(1) > 0 { for Z in 0..3 { } } return Z; }\nconst Z: i64 = 9;",
            9,
        ),
        (
            "other_function",
            "|fn a() -> i64 { if id(1) > 0 { for Z in 0..3 { } } return 0; }\nconst Z: i64 = 9;\nfn score() -> i64 { return a() + Z; }",
            9,
        ),
    ] {
        project(&format!("scope_{name}"), main, lib, right);
    }
}

/// The module text of `main.mind` with `import module;` and a loop over `var`.
fn module_bytes(module: &str, var: &str) -> Vec<u8> {
    let dir = tempfile::tempdir().expect("scratch folder");
    let put = |name: &str, text: &str| std::fs::write(dir.path().join(name), text).expect("write");
    std::fs::create_dir(dir.path().join(".git")).expect("project boundary");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n",
    );
    put("lib_a.mind", LIB);
    put(
        "lib_b.mind",
        "import lib_a;\npub fn two() -> i64 { return 2; }\n",
    );
    put(
        "main.mind",
        &format!(
            "import {module};\nfn main() -> i64 {{\n    let mut s: i64 = 0;\n    \
             for {var} in 0..3 {{ s = s + {var}; }}\n    return s;\n}}\n"
        ),
    );
    mindc(dir.path(), &["main.mind", "--emit-mic3", "main.mic3"]);
    std::fs::read(dir.path().join("main.mic3")).expect("read the module")
}

/// Only a constant or a variant that the file sees gives the loop a made name: one of a module
/// that `main.mind` does not import changes no byte of it.
#[test]
fn an_unseen_name_changes_no_byte() {
    let made = |module, var| {
        let bytes = module_bytes(module, var);
        bytes.windows(8).any(|text| text == b"__for_i_")
    };
    for var in ["K", "Red"] {
        assert!(made("lib_a", var), "the control: {var} is seen");
        assert!(!made("lib_b", var), "{var} is not seen");
    }
}
