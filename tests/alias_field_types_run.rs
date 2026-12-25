// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An alias in the field of a record, in the payload of an enum or in another alias means what it
//! means to the module that writes it, for each module that reads the value.

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, check};

/// The field of an imported struct is read by the aliases of the module that declares it: the
/// reader does not import them, or has one of the same name. Red when the schema of the project
/// keeps the name that the module wrote (no `owner_meaning` on the struct fields).
#[test]
fn a_field_of_an_imported_struct_has_the_type_its_module_gives_it() {
    let real = ("types", "pub type Real = f64\n");
    let geo = "import types;\npub struct V { x: Real, y: Real }\n\
               pub fn mk(n: i64) -> V { return V { x: 1.5 * (n as f64), y: 3.0 }; }\n";
    let score = "fn score() -> i64 { let v = geo.mk(2); let s: f64 = v.x + v.y; \
                 if s == 6.0 { return 1; } return 2; }\n";
    let main = format!("import geo;\n{score}");
    assert_both("field_f64", &main, &[real, ("geo", geo)], 1);
    let main = format!("import geo;\ntype Real = i64\n{score}");
    assert_both("field_own_alias", &main, &[real, ("geo", geo)], 1);
    assert_both(
        "field_u64",
        "import geo;\nfn score() -> i64 { let v = V { h: 0xffffffffffffffff, y: 2 }; \
         if v.h > 5 && v.h / 2 > 5 { return 1; } return 2; }\n",
        &[
            ("types", "pub type Hash = u64\n"),
            ("geo", "import types;\npub struct V { h: Hash, y: i64 }\n"),
        ],
        1,
    );
    assert_both(
        "field_u8",
        "import geo;\nfn score() -> i64 { let v = V { x: 200, y: 100 }; let s = v.x + v.y; \
         if s as i64 == 44 { return 1; } return 2; }\n",
        &[
            ("types", "pub type Byte = u8\n"),
            ("geo", "import types;\npub struct V { x: Byte, y: Byte }\n"),
        ],
        1,
    );
    // The alias of the owner has the name of a struct that the reader imports.
    assert_both(
        "field_alias_over_struct",
        "import geo;\nimport other;\nfn score() -> i64 { let v = geo.mk(); let s = v.p + v.p; \
         if s as i64 == 44 { return 1; } return 2; }\n",
        &[
            ("types", "pub type Pt = u8\n"),
            ("other", "pub struct Pt { a: i64 }\n"),
            (
                "geo",
                "import types;\npub struct V { p: Pt }\npub fn mk() -> V { return V { p: 150 }; }\n",
            ),
        ],
        1,
    );
    // The neighbour that stays: an alias of a struct.
    assert_both(
        "field_alias_of_struct",
        "import geo;\nimport types;\nfn score() -> i64 { let v = geo.mk(); let p: Pt = v.a; \
         return p.x + p.y; }\n",
        &[
            (
                "types",
                "pub struct Pt { x: i64, y: i64 }\npub type Pos = Pt\n",
            ),
            (
                "geo",
                "import types;\npub struct Seg { a: Pos, y: i64 }\n\
                 pub fn mk() -> Seg { return Seg { a: Pt { x: 3, y: 4 }, y: 2 }; }\n",
            ),
        ],
        7,
    );
}

/// An alias of an alias of a third module ends at its type, in a field and in an annotation. Red
/// when the alias targets of the project keep the bare name of the second alias.
#[test]
fn a_chain_of_imported_aliases_ends_at_its_type() {
    let far = ("t2", "pub type B = u8\n");
    let types = ("types", "import t2;\npub type A = B\n");
    let geo = "import types;\npub struct V { x: A, y: A }\n\
               pub fn sum(v: V) -> i64 { return (v.x + v.y) as i64; }\n";
    assert_both(
        "chain_field",
        "import geo;\nfn score() -> i64 { let v = V { x: 200, y: 100 }; let s = v.x + v.y; \
         if s as i64 == 44 && geo.sum(v) == 44 { return 1; } return 2; }\n",
        &[far, types, ("geo", geo)],
        1,
    );
    assert_both(
        "chain_annotation",
        "import types;\nfn score() -> i64 { let n: i64 = 300; let k: A = n as A; \
         if k as i64 == 44 { return 1; } return 2; }\n",
        &[far, types],
        1,
    );
}

/// The payload of an imported enum, as the field of a struct. Red when the payload types of the
/// project keep the name that the module wrote.
#[test]
fn a_payload_of_an_imported_enum_has_the_type_its_module_gives_it() {
    assert_both(
        "payload_f64",
        "import geo;\nfn score() -> i64 { let t = Tok::Num(3.5); \
         match t { Tok::Num(h) => (h * 2.0) as i64, Tok::End => 3 } }\n",
        &[
            ("types", "pub type Real = f64\n"),
            ("geo", "import types;\npub enum Tok { Num(Real), End }\n"),
        ],
        7,
    );
}

/// A field that names an alias its module cannot see holds an `i64`, as it did, and a warning
/// says so. Red when the check of a module no longer asks for such a name. An `i64` has none.
#[test]
fn a_field_of_a_number_alias_that_its_module_cannot_see_is_warned() {
    let geo = "import types;\npub struct V { x: Byte, y: Byte }\n";
    let main = "import geo;\nfn score() -> i64 { let v = V { x: 200, y: 100 }; let s = v.x + v.y; \
                if s as i64 == 300 { return 1; } return 2; }\n";
    let narrow = "export { Other }\ntype Byte = u8\npub struct Other { z: i64 }\n";
    let hidden = "type `Byte` is an alias of a number that this module cannot see";
    let modules: &[(&str, &str)] = &[("types", narrow), ("geo", geo)];
    assert_both("field_hidden_u8", main, modules, 1);
    let (status, said) = check("field_hidden_u8_said", main, modules);
    assert!(status == 0 && said.contains(hidden), "{status}: {said}");
    let wide = "export { Other }\ntype Byte = i64\npub struct Other { z: i64 }\n";
    assert_both(
        "field_hidden_i64",
        main,
        &[("types", wide), ("geo", geo)],
        1,
    );
}
