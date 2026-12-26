// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type alias at the head of a record literal, of a variant or of a pattern is the type that it
//! names, also through a second alias and through the alias of an imported file.
//!
//! Mutant: `alias_heads::Heads::node` without its first arm turns the record rows red.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused};

const P: &str = "struct P { x: i64, y: i64 }\ntype F = P;\n";
const E: &str = "enum E { V { x: i64, y: i64 }, N, }\ntype F = E;\n";
const READ: &str = "print(e.x * 10 + e.y); return 0; }\n";
const VARIANT: &str = "print(match e { E::V { x, y } => x * 10 + y, _ => 0, }); return 0; }\n";

#[test]
fn a_record_literal_by_an_alias_stores_each_field_in_its_place() {
    let rows = [
        (
            "let",
            "fn main() -> i64 { let e: P = F { y: 5, x: 1 }; ",
            READ,
        ),
        (
            "bare_let",
            "fn main() -> i64 { let e = F { y: 5, x: 1 }; ",
            READ,
        ),
        ("own", "fn main() -> i64 { let e = P { y: 5, x: 1 }; ", READ),
        (
            "result",
            "fn mk() -> P { return F { y: 5, x: 1 }; }\nfn main() -> i64 { let e = mk(); ",
            READ,
        ),
        (
            "argument",
            "fn g(e: P) -> i64 { return e.x * 10 + e.y; }\nfn main() -> i64 { print(g(F { y: 5, x: 1 })); ",
            "return 0; }\n",
        ),
        (
            "two_steps",
            "type G = F;\nfn main() -> i64 { let e: P = G { y: 5, x: 1 }; ",
            READ,
        ),
        (
            "in_a_field",
            "struct Q { p: P, n: i64 }\ntype R = Q;\nfn main() -> i64 { let q = R { n: 3, p: F { y: 5, x: 1 } }; let e = q.p; ",
            READ,
        ),
        (
            "let_pattern",
            "fn main() -> i64 { let e = F { y: 5, x: 1 }; let F { y, x } = e; ",
            READ,
        ),
        (
            "match_pattern",
            "fn main() -> i64 { let e = F { y: 5, x: 1 }; ",
            "print(match e { F { y, x } => x * 10 + y, }); return 0; }\n",
        ),
    ];
    for (row, main, end) in rows {
        gives(
            &format!("alias_{row}"),
            &format!("{P}{main}{end}"),
            &[],
            "15",
        );
    }
    let text = "import std.string;\nstruct S { n: i64, t: String }\ntype G = S;\nfn main() -> i64 { let p: S = G { t: \"abc\", n: 2 }; print(p.n + string_len(p.t)); return 0; }\n";
    gives("alias_text_field", text, &[], "5");
}

#[test]
fn a_variant_by_an_alias_of_its_enum_is_that_variant() {
    let rows = [
        (
            "named",
            "fn main() -> i64 { let e: E = F::V { y: 5, x: 1 }; ",
            VARIANT,
        ),
        (
            "own",
            "fn main() -> i64 { let e: E = E::V { y: 5, x: 1 }; ",
            VARIANT,
        ),
        (
            "pattern",
            "fn main() -> i64 { let e: E = E::V { y: 5, x: 1 }; ",
            "print(match e { F::V { x, y } => x * 10 + y, F::N => 0, }); return 0; }\n",
        ),
    ];
    for (row, main, end) in rows {
        gives(
            &format!("alias_variant_{row}"),
            &format!("{E}{main}{end}"),
            &[],
            "15",
        );
    }
    let tuple = "enum E { N, V(i64, i64), }\ntype F = E;\nfn main() -> i64 { let e: E = F::V(1, 5); print(match e { E::V(x, y) => x * 10 + y, E::N => 0, }); return 0; }\n";
    gives("alias_variant_tuple", tuple, &[], "15");
    let unit = "enum E { N, M, K, }\ntype F = E;\nfn main() -> i64 { let e: E = F::K; print(match e { E::N => 0, E::M => 1, E::K => 2, }); return 0; }\n";
    gives("alias_variant_unit", unit, &[], "2");
}

const LIB: Files = &[(
    "shapes",
    "pub struct P { pub x: i64, pub y: i64 }\npub type F = P;\npub fn f(p: P) -> i64 { return p.x * 10 + p.y; }\npub enum E { N, V { x: i64, y: i64 }, }\npub type G = E;\npub fn g(e: E) -> i64 { return match e { E::V { x, y } => x * 10 + y, E::N => 0, }; }\n",
)];

#[test]
fn an_alias_of_an_imported_file_names_the_type_of_that_file() {
    let rows = [
        (
            "argument",
            "fn main() -> i64 { print(shapes.f(shapes.F { y: 5, x: 1 })); return 0; }\n",
        ),
        (
            "type",
            "fn main() -> i64 { print(shapes.f(shapes.P { y: 5, x: 1 })); return 0; }\n",
        ),
        (
            "let",
            "fn main() -> i64 { let e: shapes.F = shapes.F { y: 5, x: 1 }; print(e.x * 10 + e.y); return 0; }\n",
        ),
        (
            "variant",
            "fn main() -> i64 { print(shapes.g(shapes.G::V { y: 5, x: 1 })); return 0; }\n",
        ),
        (
            "own_alias",
            "type H = shapes.F;\nfn main() -> i64 { print(shapes.f(H { y: 5, x: 1 })); return 0; }\n",
        ),
        (
            "own_alias_of_the_enum",
            "type H = shapes.G;\nfn main() -> i64 { print(shapes.g(H::V { y: 5, x: 1 })); return 0; }\n",
        ),
    ];
    for (row, main) in rows {
        let main = format!("import shapes;\n{main}");
        gives(&format!("alias_import_{row}"), &main, LIB, "15");
    }
}

#[test]
fn a_literal_by_an_alias_is_checked_as_one_of_its_type() {
    let main = |body: &str| format!("{P}fn main() -> i64 {{ {body} return 0; }}\n");
    refused(
        "alias_missing",
        &main("let e: P = F { x: 1 }; print(e.x);"),
        &[],
        "E2001",
        "`y`",
    );
    refused(
        "alias_unknown_field",
        &main("let e: P = F { x: 1, y: 2, z: 3 }; print(e.x);"),
        &[],
        "E2001",
        "`z`",
    );
    let unknown = format!("{E}fn main() -> i64 {{ let e: E = F::Q; return 0; }}\n");
    refused("alias_unknown_variant", &unknown, &[], "E2008", "`Q`");
}
