// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A record of another layout at a place of a declared record. Where a line that surely runs uses a
//! field that it misreads, the program lost a value: 0.10.8 built each program of [`LOST`] with a
//! warning, and gave 0 for 4. It is refused, also behind a second name, in a field, a part of a
//! tuple, a function or an element. Everywhere else the value is the one of 0.10.8, with a warning
//! that release 0.11 refuses the program (`stored_record_layout_run` and its neighbours).

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::project_parity::{Modules, assert_build, assert_wrong_program, check};

const DECLS: &str = "struct A { x: i64 }\nstruct B { y: f64, x: i64 }\nstruct H { a: A }\n";

/// `(name, program)`, behind [`DECLS`].
const LOST: &[(&str, &str)] = &[
    (
        "field_of_a_literal",
        r#"fn score() -> i64 { let h: H = H { a: B { y: 7.5, x: 4 } }; return h.a.x; }"#,
    ),
    (
        "assigned_field",
        r#"fn score() -> i64 { let mut h: H = H { a: A { x: 1 } }; h.a = B { y: 7.5, x: 4 }; return h.a.x; }"#,
    ),
    (
        "second_name",
        r#"fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let got: i64 = a.x; return got; }"#,
    ),
    (
        "second_name_of_an_argument",
        r#"fn f(a: A) -> i64 { let got: i64 = a.x; return got; }
fn score() -> i64 { return f(B { y: 7.5, x: 4 }); }"#,
    ),
    (
        "second_name_of_a_result",
        r#"fn mk() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let a: A = mk(); let got: i64 = a.x; return got; }"#,
    ),
    (
        "third_name",
        r#"fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let b: A = a; let got: i64 = b.x; let last = got; return last + 1; }"#,
    ),
    (
        "name_of_a_field",
        r#"fn score() -> i64 { let h: H = H { a: B { y: 7.5, x: 4 } }; let a: A = h.a; return a.x; }"#,
    ),
    (
        "second_name_of_a_call",
        r#"fn mk() -> A { return B { y: 7.5, x: 4 }; }
fn score() -> i64 { let got: i64 = mk().x; return got; }"#,
    ),
];

/// `(name, program, value)`, behind [`DECLS`]: no line that surely runs uses a misread field.
const KEPT: &[(&str, &str, i64)] = &[
    (
        "a_second_name_that_nobody_reads",
        r#"fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let b: A = a; let got: i64 = b.x; return 7; }"#,
        7,
    ),
    (
        "a_second_name_with_another_value",
        r#"fn score() -> i64 { let a: A = B { y: 7.5, x: 4 }; let mut got: i64 = a.x; got = 7; return got; }"#,
        7,
    ),
    (
        "another_field_of_the_holder",
        r#"struct K { a: A, n: i64 }
fn score() -> i64 { let k: K = K { a: B { y: 7.5, x: 4 }, n: 7 }; return k.n; }"#,
        7,
    ),
    (
        "a_field_with_the_right_record_again",
        r#"fn score() -> i64 { let mut h: H = H { a: B { y: 7.5, x: 4 } }; h.a = A { x: 7 }; return h.a.x; }"#,
        7,
    ),
    (
        "a_name_of_its_own_type",
        r#"fn score() -> i64 { let a: A = B { y: 7.5, x: 7 }; let b: B = a; return b.x; }"#,
        7,
    ),
];

/// The program is built with the warning that names release 0.11, and gives `value`.
fn assert_warned(name: &str, program: &str, modules: Modules, value: i64) {
    let (status, log) = check(&format!("{name}_check"), program, modules);
    let warned = log.contains("and this is") && log.contains("refused from 0.11 on");
    assert!(status == 0 && warned, "{name}:\n{log}");
    assert_build(name, program, modules, value);
}

#[test]
fn a_value_that_is_surely_lost_is_refused() {
    for (name, program) in LOST {
        let program = format!("{DECLS}{program}");
        assert_wrong_program(&format!("other_lost_{name}"), &program, &[], "E2001");
    }
}

#[test]
fn a_value_that_no_line_loses_is_kept() {
    for (name, program, value) in KEPT {
        let program = format!("{DECLS}{program}");
        assert_warned(&format!("other_kept_{name}"), &program, &[], *value);
    }
}

/// The record goes to a function of another module, or into a list of its record.
#[test]
fn a_record_of_another_layout_for_a_type_of_a_module_is_warned() {
    let base = "pub struct S { pub a: i64 }\npub fn seven(s: S) -> i64 { return 7; }";
    for (name, record, body) in [
        ("argument", "a: f64", "return base.seven(T { a: 7.5 });"),
        (
            "element",
            "a: i32",
            "let mut v: array<base.S> = []; v.push(T { a: 7 }); return 7;",
        ),
    ] {
        let program =
            format!("import base;\nstruct T {{ {record} }}\nfn score() -> i64 {{ {body} }}");
        let name = format!("other_module_{name}");
        assert_warned(&name, &program, &[("base", base)], 7);
    }
}
