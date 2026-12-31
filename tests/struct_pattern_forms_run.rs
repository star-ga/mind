// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A struct pattern may name some of the fields, and may name the struct by a type alias.
//!
//! A field that the pattern does not name is not read, and each name that it does bind is the
//! field of that name, never the address of the record. Every right value is worked out from the
//! source.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test struct_pattern_forms_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "common/scope_rows.rs"]
mod scope_rows;

use common::project_parity::{assert_both, assert_refused};
use scope_rows::values;

const DECLS: &str = "struct S { a: i64, b: i64 }\ntype Al = S;\ntype Al2 = Al;\ntype Small = u8;\n\
    struct Deep { p: S, q: i64 }\nstruct Held { p: S, w: Small }\n\
    struct Far { p: Al2 }\n\
    fn mk(c: i64) -> S { return S { a: c, b: 9 }; }\n";

/// `argument right-value body`; `c` is known at run time only.
const ROWS: &str = "
// A field that the pattern does not name is not read.
3 3 return match mk(c) { S { a } => a, };
3 9 return match mk(c) { S { b } => b, };
3 7 return match mk(c) { S { a } => 7, };
3 1 return match mk(c) { S { a: 3 } => 1, _ => 2, };
4 2 return match mk(c) { S { a: 3 } => 1, _ => 2, };
3 5 return match mk(c) { S { b } if b == 9 => 5, _ => 6, };
3 3 let d: Deep = Deep { p: mk(c), q: 1 }; return match d { Deep { p: S { a } } => a, };
// `..` says in words that the other fields are not read.
3 3 return match mk(c) { S { a, .. } => a, };
3 9 return match mk(c) { S { b, .. } => b, };
3 309 return match mk(c) { Al { b, a, .. } => a * 100 + b, };
// A type alias of a struct is that struct: as the pattern, inside of one and as a field type.
3 5 let s: S = mk(c); return match s { Al { a: _ } => 5, };
3 309 return match mk(c) { Al2 { a, b } => a * 100 + b, };
3 309 return match mk(c) { Al { a, b: _ } if a > 5 => a, S { a, b } => a * 100 + b, };
3 3 let d: Deep = Deep { p: mk(c), q: 1 }; return match d { Deep { p: Al { a }, q: _ } => a, };
3 1 let h: Held = Held { p: mk(c), w: 3 }; return match h { Held { p: S { a }, w: 3 } => if a == c { 1 } else { 2 }, _ => 9, };
";

#[test]
fn a_pattern_of_some_fields_or_of_an_alias_reads_the_fields() {
    values(DECLS, ROWS);
}

/// A field whose written type is an alias of a struct is not read: `f.p.a` and the pattern that reads
/// it are refused, and never give another value.
#[test]
fn a_field_of_an_alias_type_is_refused_and_not_read_wrong() {
    let bodies = [
        ("match", "return match f { Far { p: S { a } } => a, };"),
        ("field", "return f.p.a;"),
        ("store", "f.p.b = 4; return f.p.a * f.p.b;"),
    ];
    for (name, body) in bodies {
        let program =
            format!("{DECLS}fn score() -> i64 {{ let mut f: Far = Far {{ p: mk(3) }}; {body} }}");
        let needles = ["E6009", "struct field"];
        assert_refused(&format!("alias_field_{name}"), &program, &[], &needles);
    }
}

#[test]
fn an_alias_of_an_imported_struct_is_that_struct() {
    let lib: &[(&str, &str)] = &[(
        "shapes",
        "pub struct P { x: i64, y: i64 }\npub type Al = P;\npub fn mk(k: i64) -> P { return P { x: k, y: 9 }; }\n",
    )];
    let main = "import shapes;\nfn score() -> i64 { let p: shapes.P = shapes.mk(3); return match p { shapes.Al { x } => x, }; }";
    assert_both("struct_pattern_imported_alias", main, lib, 3);
}
