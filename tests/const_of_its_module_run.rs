// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant of another module has the value that its own module gives it.
//!
//! Before, the value was worked out in the reading module: a call in it, a variant of an enum
//! and a bare name could each bind a declaration of the reader or of a module that the reader
//! does not import.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_of_its_module_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_refused, check};

/// Name, `main.mind` without `main`, the modules, and `score()`.
const RIGHT: &[(&str, &str, Modules, i64)] = &[
    (
        "call_of_own_function",
        "import rates;\nfn twice(x: i64) -> i64 { return x + 3; }\n\
         fn score() -> i64 { return rates.BASE + twice(1); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { return x * 2; }\n\
             const BASE: i64 = twice(20);\n",
        )],
        44,
    ),
    (
        "call_by_qualified_reads",
        "import lib_b;\nfn twice(x: i64) -> i64 { return x * 1000; }\n\
         fn score() -> i64 { return lib_b.A * 10 + lib_b.a() + twice(0); }",
        &[(
            "lib_b",
            "fn twice(x: i64) -> i64 { return x * 2; }\n\
             pub const A: i64 = twice(4);\npub fn a() -> i64 { return A; }\n",
        )],
        88,
    ),
    (
        "chain_of_calls_and_constants",
        "import chain;\nfn twice(x: i64) -> i64 { return x; }\n\
         fn quad(x: i64) -> i64 { return x; }\n\
         fn score() -> i64 { return chain.B + twice(0) + quad(0); }",
        &[(
            "chain",
            "const S: i64 = 1;\nfn twice(x: i64) -> i64 { return x * 2; }\n\
             fn quad(x: i64) -> i64 { twice(twice(x + S)) }\n\
             pub const A: i64 = quad(2);\npub const B: i64 = A + 1;\n",
        )],
        13,
    ),
    (
        "narrow_argument_of_i64_parameter",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 4000000000 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: i32 = 2000000000;\nfn dbl(x: i64) -> i64 { return x * 2; }\n\
             pub const BIG: i64 = dbl(X);\n",
        )],
        1,
    ),
    (
        "unsigned_argument_of_i64_parameter",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 8000000000 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: u32 = 4000000000;\nfn dbl(x: i64) -> i64 { return x * 2; }\n\
             pub const BIG: i64 = dbl(X);\n",
        )],
        1,
    ),
    (
        "narrow_argument_through_two_calls",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 4000000002 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: i32 = 2000000000;\nfn inc(x: i64) -> i64 { return x + 1; }\n\
             fn dbl(x: i64) -> i64 { return x * 2; }\npub const BIG: i64 = dbl(inc(X));\n",
        )],
        1,
    ),
    (
        "narrow_constant_as_i64_result",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 6000000000 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: i32 = 2000000000;\nconst THREE: i64 = 3;\n\
             fn x() -> i64 { return X as i64; }\npub const BIG: i64 = x() * THREE;\n",
        )],
        1,
    ),
    (
        "sum_of_narrow_constants_as_argument",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 0 - 294967296 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: i32 = 2000000000;\nfn id(x: i64) -> i64 { return x; }\npub const BIG: i64 = id(X + X);\n",
        )],
        1,
    ),
    (
        "byte_parameter_stays_a_call",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 44 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: i64 = 300;\nfn id(x: u8) -> i64 { return x as i64; }\npub const BIG: i64 = id(X as u8);\n",
        )],
        1,
    ),
    (
        "unsigned_parameter_stays_a_call",
        "import lib_k;\nfn score() -> i64 { if lib_k.BIG == 8000000000 { return 1; } return 2; }",
        &[(
            "lib_k",
            "const X: u32 = 4000000000;\nfn dbl(x: u32) -> i64 { return (x as i64) * 2; }\npub const BIG: i64 = dbl(X);\n",
        )],
        1,
    ),
    (
        "variant_of_own_enum",
        "import left;\nenum Mode { On, Off }\n\
         fn score() -> i64 { return left.code(left.START); }",
        &[(
            "left",
            "pub enum Mode { Off, On }\npub const START: Mode = Mode::On;\n\
             pub fn code(m: Mode) -> i64 { match m { Mode::On => 7, Mode::Off => 3 } }\n",
        )],
        7,
    ),
    (
        "private_constant_of_sibling",
        "import aaa;\nimport bbb;\nfn score() -> i64 { return K + aaa.fa() - 2; }",
        &[
            (
                "aaa",
                "export { fa }\nconst K: i64 = 1 + 1;\nfn fa() -> i64 { return K; }\n",
            ),
            ("bbb", "pub const K: i64 = 2 + 3;\n"),
        ],
        5,
    ),
    (
        "private_constant_behind_an_import",
        "import lib_b;\nfn score() -> i64 { return LIMIT + lib_b.LIMIT + lib_b.sum(); }",
        &[
            (
                "lib_a",
                "export { low }\nconst LIMIT: i64 = 2 * 5;\nfn low() -> i64 { return LIMIT; }\n",
            ),
            (
                "lib_b",
                "import lib_a;\npub const LIMIT: i64 = 20;\n\
                 pub fn sum() -> i64 { return lib_a.low() + LIMIT; }\n",
            ),
        ],
        70,
    ),
    (
        "computed_constant_that_nobody_imports",
        "import lib_b;\nfn score() -> i64 { return LIMIT; }",
        &[
            ("a_old", "pub const LIMIT: i64 = 2 * 5;\n"),
            ("lib_b", "pub const LIMIT: i64 = 20;\n"),
        ],
        20,
    ),
    (
        "literal_that_nobody_imports",
        "import lib_b;\nfn score() -> i64 { return LIMIT; }",
        &[
            ("a_old", "pub const LIMIT: i64 = 10;\n"),
            ("lib_b", "pub const LIMIT: i64 = 20;\n"),
        ],
        20,
    ),
    (
        "each_reader_takes_its_import",
        "import yy;\nimport zz;\nfn score() -> i64 { return K * 10 + zz.g(); }",
        &[
            ("xx", "pub const K: i64 = 1 + 1;\n"),
            ("yy", "pub const K: i64 = 2 + 3;\n"),
            ("zz", "import xx;\npub fn g() -> i64 { return K; }\n"),
        ],
        52,
    ),
    (
        "qualifier_is_the_file_name",
        "import helper;\nconst K: i64 = 9;\nfn score() -> i64 { return helper.K * 10 + K; }",
        &[("util/helper", "pub const K: i64 = 5;\n")],
        59,
    ),
];

#[test]
fn a_constant_keeps_the_value_of_its_module() {
    for (stem, main, modules, expected) in RIGHT {
        assert_both(stem, main, modules, *expected);
    }
}

/// A literal beside a call in a constant of another module is refused by name. The form that
/// builds is the row `narrow_constant_as_i64_result` of `RIGHT`.
#[test]
fn a_literal_beside_a_call_in_an_imported_constant_is_refused() {
    let main = "import lib_k;\nfn score() -> i64 { return lib_k.BIG; }";
    let modules = [(
        "lib_k",
        "const X: i32 = 2000000000;\nfn x() -> i64 { return X; }\npub const BIG: i64 = x() * 3;\n",
    )];
    let (status, log) = check("literal_beside_a_call_check", main, &modules);
    assert_eq!(status, 1, "{log}");
    let message = "incompatible types in binary operation";
    assert!(
        log.contains("[type_check::E2001]") && log.contains(message),
        "{log}"
    );
    assert_refused(
        "literal_beside_a_call",
        main,
        &modules,
        &["[E2001]", message],
    );
}

#[test]
fn a_call_that_cannot_be_written_out_stays_refused() {
    assert_refused(
        "call_with_a_body",
        "import rates;\nfn twice(x: i64) -> i64 { return x + 3; }\n\
         fn score() -> i64 { return rates.BASE + twice(1); }",
        &[(
            "rates",
            "export { BASE }\n\
             fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\n\
             const BASE: i64 = twice(20);\n",
        )],
        &["imported_constant_call", "twice"],
    );
}

/// Each argument is copied to each use of its parameter: the value has a limit in nodes.
#[test]
fn a_value_that_would_grow_too_large_stays_a_call() {
    assert_both(
        "doubled_eight_times",
        "import rates;\nfn score() -> i64 { return rates.BASE - 200; }",
        &[(
            "rates",
            "export { BASE }\nfn d(x: i64) -> i64 { x + x }\n\
             const BASE: i64 = d(d(d(d(d(d(d(d(1))))))));\n",
        )],
        56,
    );
    assert_refused(
        "ten_uses_five_deep",
        "import rates;\nfn t(x: i64) -> i64 { return x; }\n\
         fn score() -> i64 { return rates.BASE + t(1); }",
        &[(
            "rates",
            "export { BASE }\n\
             fn t(x: i64) -> i64 { x + x + x + x + x + x + x + x + x + x }\n\
             const BASE: i64 = t(t(t(t(t(1)))));\n",
        )],
        &["imported_constant_call", "`t`"],
    );
}

#[test]
fn an_argument_that_the_body_does_not_read_is_not_dropped() {
    assert_refused(
        "unread_argument",
        "import rates;\nfn seven(x: i64) -> i64 { return x; }\n\
         fn score() -> i64 { return rates.BASE + seven(1); }",
        &[(
            "rates",
            "export { BASE }\nfn seven(x: i64) -> i64 { 7 }\n\
             const BASE: i64 = seven(1 / 0);\n",
        )],
        &["imported_constant_call", "`seven`"],
    );
}
