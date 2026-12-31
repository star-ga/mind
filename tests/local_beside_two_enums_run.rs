// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A local with the name of an enum, in a project that has two enums of that name. The second one
//! changes nothing, also where no file imports it: `color.red` reads the field of the local, or the
//! binding is refused because it hides the import (`E2730`).
//!
//! Mutants: a path with the module of the enum (`crate.near::color::red`) is no path of the local;
//! the second reading of the source names the enum again.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test local_beside_two_enums_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, assert_wrong_program};

const NEAR: (&str, &str) = ("near", "pub enum color { red, green }\n");
/// The other files of the project: none, and each kind of a second enum.
const SECOND: [(&str, Option<&str>); 4] = [
    ("no_second", None),
    ("turned", Some("pub enum color { green, red }\n")),
    ("the_same", Some("pub enum color { red, green }\n")),
    ("without_pub", Some("enum color { green, red }\n")),
];
const LOCAL: &str = "let mut color = P { red: 7, green: 9 };";
const READ: &str = "color.red * 10 + color.green";

/// Each kind of local that can have the name of the enum, read by its fields: a declaration, the
/// statements of `score` and the value.
fn kinds() -> [(&'static str, String, String, i64); 6] {
    let see = format!("fn see(color: P) -> i64 {{ return {READ}; }}\n");
    let given = "P { red: 7, green: 9 }";
    let none = String::new;
    [
        ("let", none(), format!("{LOCAL} return {READ};"), 79),
        (
            "store",
            none(),
            format!("{LOCAL} color.red = 4; return {READ};"),
            49,
        ),
        (
            "add",
            none(),
            format!("{LOCAL} color.red += 1; return {READ};"),
            89,
        ),
        ("parameter", see, format!("return see({given});"), 79),
        (
            "loop",
            none(),
            format!(
                "let mut s = 0; for color in [{given}, {given}] {{ s = s + {READ}; }} return s;"
            ),
            158,
        ),
        (
            "pattern",
            none(),
            format!("let p = {given}; return match p {{ color => {READ} }};"),
            79,
        ),
    ]
}

/// One program beside each second file: `imports`, `declared` and the statements of `score`.
fn beside_each(
    stem: &str,
    (imports, declared, body): (&str, &str, &str),
    judge: impl Fn(&str, &str, &[(&str, &str)]),
) {
    let main = format!(
        "{imports}struct P {{ red: i64, green: i64 }}\nstruct Q {{ x: i64 }}\n{declared}\
         fn score() -> i64 {{ {body} }}"
    );
    for (name, second) in SECOND {
        let files: Vec<_> = [Some(NEAR), second.map(|text| ("aa", text))]
            .into_iter()
            .flatten()
            .collect();
        judge(&format!("two_enums_{stem}_{name}"), &main, &files);
    }
}

#[test]
fn a_local_that_hides_an_imported_enum_is_refused_beside_a_second_one() {
    for (kind, declared, body, _) in kinds() {
        let program = ("use near.color;\n", &*declared, &*body);
        beside_each(&format!("hides_{kind}"), program, |stem, main, files| {
            assert_wrong_program(stem, main, files, "E2730");
        });
    }
}

#[test]
fn a_local_keeps_its_fields_beside_two_enums_of_its_name() {
    let both = [NEAR, ("aa", "pub enum color { green, red }\n")];
    for (kind, declared, body, value) in kinds() {
        let program = ("import near;\n", &*declared, &*body);
        beside_each(kind, program, |stem, main, files| {
            assert_both(stem, main, files, value);
        });
        let main = format!(
            "import aa;\nimport near;\nstruct P {{ red: i64, green: i64 }}\n{declared}\
             fn score() -> i64 {{ {body} }}"
        );
        assert_both(&format!("two_enums_{kind}_both"), &main, &both, value);
    }
}

/// The twins: a local whose value has no such field, and the enum itself.
#[test]
fn a_local_without_such_a_field_and_the_enum_stay() {
    let rows = [
        ("other_field", "let color = Q { x: 3 }; return color.x;", 3),
        (
            "the_enum",
            "let c = color.green; return match c { color.red => 1, color.green => 2 };",
            2,
        ),
    ];
    for (stem, body, value) in rows {
        beside_each(
            stem,
            ("use near.color;\n", "", body),
            |stem, main, files| {
                assert_both(stem, main, files, value);
            },
        );
    }
}
