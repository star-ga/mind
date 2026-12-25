// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! A call in the value of a constant reaches the function that the constant's module means.
//!
//! The value is lowered where the constant is read. Where that can reach another function, the
//! build refuses the read by name; a program without such a second function keeps its value.
//! The bodies here assign to a binding, so that the call stays a call.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test const_call_binding_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{Modules, assert_both, assert_build, assert_refused};

/// Name, `main.mind` without `main`, the modules, and `score()`.
const RIGHT: &[(&str, &str, Modules, i64)] = &[
    (
        "only_the_owner_has_the_name",
        "import rates;\nfn score() -> i64 { return rates.BASE; }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        40,
    ),
    (
        "public_function_beside_a_private_one",
        "import rates;\nimport other;\nfn score() -> i64 { return rates.BASE + other.one(); }",
        &[
            (
                "rates",
                "export { BASE }\npub fn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
            ),
            (
                "other",
                "pub fn one() -> i64 { return 1; }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y + 3; return y; }\n",
            ),
        ],
        41,
    ),
    (
        "reader_has_the_same_function",
        "import rates;\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nfn score() -> i64 { return rates.BASE + twice(1); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        42,
    ),
    (
        "reader_has_a_function_of_another_name",
        "import rates;\nfn thrice(x: i64) -> i64 { let mut y: i64 = x; y = y * 3; return y; }\nfn score() -> i64 { return rates.BASE + thrice(1); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        43,
    ),
    (
        "constant_in_a_constant",
        "import rates;\nfn score() -> i64 { return rates.TOP; }",
        &[(
            "rates",
            "export { BASE, TOP }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\nconst TOP: i64 = BASE + BASE + 1;\n",
        )],
        81,
    ),
    (
        "through_a_second_module",
        "import aa;\nfn score() -> i64 { return aa.A; }",
        &[
            ("aa", "import bb;\npub const A: i64 = bb.B + 1;\n"),
            (
                "bb",
                "export { B }\nfn g(x: i64) -> i64 { let mut y: i64 = x; y = y * 3; return y; }\nconst B: i64 = g(1);\n",
            ),
        ],
        4,
    ),
    (
        "function_of_a_module_the_owner_imports",
        "import rates;\nfn score() -> i64 { return rates.BASE; }",
        &[
            (
                "rates",
                "import help;\npub const BASE: i64 = help.scale(20);\n",
            ),
            (
                "help",
                "pub fn scale(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\n",
            ),
        ],
        40,
    ),
    (
        "local_of_the_constants_name",
        "import rates;\nfn score() -> i64 { let BASE: i64 = rates.BASE; return BASE; }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        40,
    ),
    (
        "parameter_of_the_constants_name",
        "import rates;\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y + 3; return y; }\nfn id(BASE: i64) -> i64 { return BASE; }\nfn score() -> i64 { return id(7) + twice(0); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        10,
    ),
    (
        "constant_of_the_reader",
        "import rates;\nconst BASE: i64 = 7;\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y + 3; return y; }\nfn score() -> i64 { return BASE + twice(0); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        10,
    ),
    (
        "third_module_with_another_name",
        "import rates;\nimport other;\nfn score() -> i64 { return rates.BASE + other.one(); }",
        &[
            (
                "rates",
                "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
            ),
            (
                "other",
                "pub fn one() -> i64 { return 1; }\nfn thrice(x: i64) -> i64 { let mut y: i64 = x; y = y * 3; return y; }\n",
            ),
        ],
        41,
    ),
];

/// Name, `main.mind` without `main`, the modules, and the function that the refusal names.
const REFUSED: &[(&str, &str, Modules, &str)] = &[
    (
        "function_of_a_third_module",
        "import rates;\nimport other;\nfn score() -> i64 { return rates.BASE + other.one(); }",
        &[
            (
                "rates",
                "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
            ),
            (
                "other",
                "pub fn one() -> i64 { return 1; }\npub fn twice(x: i64) -> i64 { return x + 3; }\n",
            ),
        ],
        "`twice`",
    ),
    (
        "third_module_function_for_std",
        "import rates;\nimport other;\nfn score() -> i64 { return rates.R + other.one(); }",
        &[
            (
                "rates",
                "import std.bignum_text;\npub const R: i64 = big_digit(55, 10);\n",
            ),
            (
                "other",
                "pub fn one() -> i64 { return 1; }\npub fn big_digit(c: i64, b: i64) -> i64 { return 99; }\n",
            ),
        ],
        "`big_digit`",
    ),
    (
        "constant_through_a_second_module",
        "import aa;\nfn g(x: i64) -> i64 { let y: i64 = x + 50; return y; }\nfn score() -> i64 { return aa.A + g(0) - 50; }",
        &[
            ("aa", "import bb;\npub const A: i64 = bb.B + 1;\n"),
            (
                "bb",
                "export { B }\nfn g(x: i64) -> i64 { let mut y: i64 = x; y = y * 3; return y; }\nconst B: i64 = g(1);\n",
            ),
        ],
        "`g`",
    ),
    (
        "local_that_takes_the_constants_name",
        "import rates;\nfn twice(x: i64) -> i64 { return x + 3; }\nfn score() -> i64 { let BASE: i64 = rates.BASE; return BASE + twice(0); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        "`twice`",
    ),
    (
        "constant_read_through_pub_import",
        "import hub;\nfn twice(x: i64) -> i64 { return x + 3; }\nfn score() -> i64 { return hub.BASE + twice(0); }",
        &[
            ("hub", "pub import rates;\n"),
            (
                "rates",
                "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
            ),
        ],
        "`twice`",
    ),
    (
        "qualified_read_beside_an_own_constant",
        "import rates;\nconst BASE: i64 = 7;\nfn twice(x: i64) -> i64 { return x + 3; }\nfn score() -> i64 { return rates.BASE + BASE + twice(0); }",
        &[(
            "rates",
            "export { BASE }\nfn twice(x: i64) -> i64 { let mut y: i64 = x; y = y * 2; return y; }\nconst BASE: i64 = twice(20);\n",
        )],
        "`twice`",
    ),
];

#[test]
fn a_call_that_only_its_own_function_can_take_keeps_its_value() {
    for (stem, main, modules, expected) in RIGHT {
        assert_both(stem, main, modules, *expected);
    }
}

#[test]
fn a_call_that_would_reach_another_function_is_refused_by_name() {
    for (stem, main, modules, callee) in REFUSED {
        assert_refused(stem, main, modules, &["imported_constant_call", callee]);
    }
}

/// One constant has one value: the reader computes no `max` of the language where the module of
/// the constant binds the function of another module.
#[test]
fn a_name_of_the_language_means_the_same_to_the_reader_and_the_owner() {
    let rates = "pub const M: i64 = max(3, 4);\npub fn own() -> i64 { return M; }\n";
    let other = "pub fn max(a: i64, b: i64) -> i64 { return a + b; }\n";
    let main = "import rates;\nimport other;\n\
                fn score() -> i64 { return rates.M * 10 + rates.own(); }";
    let modules: Modules = &[("rates", rates), ("other", other)];
    assert_build("max_of_another_module", main, modules, 77);
    let own = format!("fn max(a: i64, b: i64) -> i64 {{ return a * b; }}\n{rates}");
    let modules: Modules = &[("rates", &own), ("other", other)];
    assert_build("max_of_the_owner", main, modules, 132);
    // A function that its file does not show is no function of another one.
    let hidden = "fn max(a: i64, b: i64) -> i64 { return a + b; }\n\
                  pub fn one() -> i64 { return max(1, 0); }\n";
    let modules: Modules = &[("rates", rates), ("other", hidden)];
    assert_build("max_that_is_not_shown", main, modules, 44);
    let main = "import rates;\nfn max(a: i64, b: i64) -> i64 { return a - b; }\n\
                fn score() -> i64 { return rates.M * 10 + rates.own() + max(1, 1); }";
    let modules: Modules = &[("rates", rates)];
    assert_build("max_of_the_reader", main, modules, 44);
}
