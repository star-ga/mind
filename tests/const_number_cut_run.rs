// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `const N: u8 = 200; const M = N + 100;` is 44: the literal takes the type beside it, and a
//! `u8` holds that part of 300. The value was cut without a word. The check and the build name
//! the whole number and the value now. A number that fits, and a cast to a wider type, stay
//! without a warning.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_number_cut_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, check};
use common::{require_mindc, scratch_dir};

const WORDS: &str = "the number of this expression is ";

/// The name of the program, the program, its value, and the end of the warning.
const CUT: &[(&str, &str, i64, &str)] = &[
    (
        "constant",
        "const N: u8 = 200;\nconst M = N + 100;\nfn score() -> i64 { return M as i64; }",
        44,
        "300, which `u8` does not hold: its value is 44",
    ),
    (
        "wide_place",
        "const N: u8 = 200;\nconst M: i64 = N + 100;\nfn score() -> i64 { return M; }",
        44,
        "300, which `u8` does not hold: its value is 44",
    ),
    (
        "two_constants",
        "const N: u8 = 200;\nconst K: u8 = 100;\nconst M = N + K;\n\
         fn score() -> i64 { return M as i64; }",
        44,
        "300, which `u8` does not hold: its value is 44",
    ),
    (
        "difference",
        "const N: u8 = 5;\nconst M = N - 10;\nfn score() -> i64 { return M as i64; }",
        251,
        "-5, which `u8` does not hold: its value is 251",
    ),
    (
        "product",
        "const N: i32 = 2000000000;\nconst M = N * 2;\n\
         fn score() -> i64 { if M == -294967296 { return 1; } return 0; }",
        1,
        "4000000000, which `i32` does not hold: its value is -294967296",
    ),
    (
        "let",
        "const N: u8 = 200;\nfn score() -> i64 { let m = N + 100; return m as i64; }",
        44,
        "300, which `u8` does not hold: its value is 44",
    ),
    (
        "second_name",
        "const M = K;\nconst K = N;\nconst N: u8 = 200;\n\
         fn score() -> i64 { let m = M + 100; return m as i64; }",
        44,
        "300, which `u8` does not hold: its value is 44",
    ),
    (
        "below_zero",
        "const N: i8 = -100;\nconst M: i64 = N - 100;\nfn score() -> i64 { return M; }",
        56,
        "-200, which `i8` does not hold: its value is 56",
    ),
];

/// Constants of another module: the name of the program, the program, and its value.
const FAR: &[(&str, &str, i64)] = &[
    (
        "far_let",
        "import lib_k;\nfn score() -> i64 { let m = lib_k.N + 100; return m as i64; }",
        44,
    ),
    (
        "far_constant",
        "import lib_k;\nconst M: i64 = lib_k.N + 100;\nfn score() -> i64 { return M; }",
        44,
    ),
    (
        "far_beside_an_own_one",
        "import lib_k;\nconst N: u8 = 5;\n\
         fn score() -> i64 { let m = lib_k.N + 100; return m as i64; }",
        44,
    ),
];

/// The name of the program, the program, and its value.
const WHOLE: &[(&str, &str, i64)] = &[
    (
        "fits",
        "const N: u8 = 20;\nconst M = N + 100;\nfn score() -> i64 { return M as i64; }",
        120,
    ),
    (
        "cast",
        "const N: u8 = 100;\nconst M = (N as i64) + 150;\nfn score() -> i64 { return M; }",
        250,
    ),
    (
        "below_zero_fits",
        "const N: i8 = -100;\nconst M: i64 = N + 101;\nfn score() -> i64 { return M; }",
        1,
    ),
    (
        "wide_constant",
        "const N: i64 = 100;\nconst M = N + 150;\nfn score() -> i64 { return M; }",
        250,
    ),
    (
        "local_of_the_name",
        "const N: u8 = 200;\nfn score() -> i64 { let N: i64 = 100; let m = N + 150; return m; }",
        250,
    ),
];

/// What the build of a program with one other module says.
fn build_log(stem: &str, main: &str, module: (&str, &str)) -> String {
    let dir = scratch_dir("const_number_cut").join(stem);
    std::fs::create_dir_all(&dir).expect("folder");
    let project =
        "[package]\nname = \"cut\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    let main = format!("{main}\nfn main() -> i64 {{ return score(); }}\n");
    let other = format!("{}.mind", module.0);
    let files = [
        ("Mind.toml", project),
        ("main.mind", &main),
        (&other, module.1),
    ];
    for (name, text) in files {
        std::fs::write(dir.join(name), text).expect("file");
    }
    let out = std::process::Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg("--out=p.bin")
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned()
}

#[test]
fn a_number_that_its_type_cuts_is_named() {
    for (stem, source, value, end) in CUT {
        assert_both(stem, source, &[], *value);
        let (status, said) = check(stem, source, &[]);
        let warned = said.contains(&format!("{WORDS}{end}"));
        assert!(status == 0 && warned, "{stem}:\n{said}");
    }
}

/// The values of another module are known to a build, not to `mindc check`.
#[test]
fn a_build_names_the_cut_number_of_another_module() {
    let modules = [("lib_k", "pub const N: u8 = 200;\n")];
    for (stem, source, value) in FAR {
        assert_both(stem, source, &modules, *value);
        let said = build_log(stem, source, modules[0]);
        let end = "300, which `u8` does not hold: its value is 44";
        assert!(said.contains(&format!("{WORDS}{end}")), "{stem}:\n{said}");
    }
}

/// Mutant: the constant of the other module gives the number, though this file has its own `N`.
#[test]
fn an_own_constant_hides_the_one_of_another_module() {
    let source = "import lib_k;\nconst B: u8 = 10;\nconst N: u8 = B + 5;\n\
         fn score() -> i64 { let m = N + 100; return (m as i64) + lib_k.zero(); }";
    let module = (
        "lib_k",
        "pub const N: u8 = 200;\npub fn zero() -> i64 { return 0; }\n",
    );
    assert_both("own_beside_far", source, &[module], 115);
    let said = build_log("own_beside_far", source, module);
    assert!(!said.contains(WORDS), "{said}");
}

#[test]
fn a_whole_number_has_no_warning() {
    for (stem, source, value) in WHOLE {
        assert_both(stem, source, &[], *value);
        let (status, said) = check(stem, source, &[]);
        assert!(status == 0 && !said.contains(WORDS), "{stem}:\n{said}");
    }
}
