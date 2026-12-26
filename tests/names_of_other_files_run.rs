// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name means in a project of several files: an item without `pub` hides none, the name of
//! a struct is the one of the module that the file names, and a function on the name of a list or
//! a map of std is the one of std.
//!
//! Mutants, each one turns its test red: `bare_select::drop_private` without `given`;
//! `link_names::hides_private` without the built-in names; `import_paths` without the item;
//! `resolve_import` without the recorded targets; the call in `lower` without `by_type`;
//! `private_items::check` that returns at once; `names_apart::check` that returns at once.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, never_gives, refused, warned};

fn main_of(imports: &str, body: &str) -> String {
    format!("{imports}fn main() -> i64 {{ {body} return 0; }}\n")
}

#[test]
fn an_item_without_pub_hides_none() {
    let part: Files = &[
        ("a", "pub fn part(x: i64) -> i64 { return x + 1; }\n"),
        (
            "b",
            "fn part(x: i64) -> i64 { return 1000; }\npub fn g() -> i64 { return part(1); }\n",
        ),
    ];
    let main = main_of("import a;\nimport b;\n", "print(part(1)); print(b.g());");
    gives("pub_beside_private", &main, part, "2 1000");
    let limit: Files = &[
        ("a", "pub struct P { x: i64, y: i64 }\n"),
        (
            "b",
            "struct P { y: i64, x: i64 }\npub fn g() -> i64 { let p = P { x: 1, y: 2 }; return p.y; }\n",
        ),
    ];
    let body = "let p = P { x: 3, y: 4 }; print(p.x * 10 + p.y); print(b.g());";
    let main = main_of("import a;\nimport b;\n", body);
    gives("pub_struct_beside_private", &main, limit, "34 2");
}

/// The build of `max(9, 2)` without an import is not decided here, only that it is no 1000.
#[test]
fn a_private_function_is_never_a_name_of_the_compiler() {
    let side: Files = &[(
        "side",
        "fn max(a: i64, b: i64) -> i64 { return 1000; }\npub fn g() -> i64 { return max(1, 2); }\n",
    )];
    let imported = main_of("import side;\n", "print(max(9, 2));");
    never_gives("private_max", &imported, side, "1000");
    never_gives(
        "private_max_alone",
        &main_of("", "print(max(9, 2));"),
        side,
        "1000",
    );
    let own = main_of("import side;\n", "print(side.g());");
    gives("private_max_in_its_file", &own, side, "1000");
}

#[test]
fn a_use_of_an_item_without_pub_is_named() {
    let side = |word: &str| {
        format!(
            "{word}fn hid(x: i64) -> i64 {{ return x + 1; }}\n{word}struct S {{ x: i64 }}\n\
             {word}enum E {{ A, B }}\npub fn g() -> i64 {{ return 5; }}\n"
        )
    };
    let rows = [
        ("function", "print(hid(1));", "`hid` of `side`", "2"),
        ("by_module", "print(side.hid(1));", "`hid` of `side`", "2"),
        (
            "struct",
            "let s = S { x: 4 }; print(s.x);",
            "`S` of `side`",
            "4",
        ),
        ("enum", "print(E::B as i64);", "`E` of `side`", "1"),
    ];
    for (row, body, said, want) in rows {
        let main = main_of("import side;\n", body);
        let private = side("");
        let row = format!("private_{row}");
        gives(&row, &main, &[("side", &private)], want);
        warned(&row, &main, &[("side", &private)], "private_item", said);
        let shown = side("pub ");
        gives(&format!("pub_{row}"), &main, &[("side", &shown)], want);
        warned(&format!("pub_{row}"), &main, &[("side", &shown)], "", "");
    }
    let block = |word: &str, body: &str| {
        format!(
            "module m {{ {word}fn hid(x: i64) -> i64 {{ return x + 1; }} pub fn t() -> i64 {{ return hid(1); }} }}\n{}",
            main_of("", body)
        )
    };
    let used = block("", "print(hid(1));");
    gives("private_block", &used, &[], "2");
    warned(
        "private_block",
        &used,
        &[],
        "private_item",
        "`module` block",
    );
    let shown = block("pub ", "print(hid(1));");
    warned("pub_block", &shown, &[], "", "");
    let inside = block("", "print(t());");
    warned("private_in_its_block", &inside, &[], "", "");
    let local = main_of("import side;\n", "let hid: i64 = 3; print(hid + side.g());");
    warned("own_value", &local, &[("side", &side(""))], "", "");
}

const SIDE: &str = "pub struct Pair { a: i64, b: i64 }\npub fn first(p: Pair) -> i64 { return p.a; }\npub fn mk() -> Pair { return Pair { a: 1, b: 2 }; }\n";
const ZED: &str = "pub struct Pair { b: i64, a: i64 }\n";

#[test]
fn a_struct_is_the_one_of_the_module_that_the_file_names() {
    let files: Files = &[("side", SIDE), ("zed", ZED)];
    let made = "let p = Pair { a: 1, b: 2 }; print(side.first(p));";
    let both = "import side;\nimport zed;\n";
    let item = format!("use side.Pair;\n{both}");
    gives("item_import", &main_of(&item, made), files, "1");
    let last = format!("{both}use side.Pair;\n");
    gives("item_import_last", &main_of(&last, made), files, "1");
    let typed = "let p = side.mk(); let q: Pair = p; print(q.a);";
    gives("item_import_type", &main_of(&item, typed), files, "1");
    let word =
        "let p = side.Pair { a: 1, b: 2 }; let q = zed.Pair { a: 3, b: 4 }; print(p.a * 10 + q.a);";
    gives("by_module", &main_of(both, word), files, "13");
    gives("one_import", &main_of("import side;\n", made), files, "1");
    let said = "ambiguous bare type `Pair`";
    refused("two_imports", &main_of(both, made), files, "E2002", said);
    let below: Files = &[("sub/pair", SIDE), ("zed", ZED)];
    let made = "let p = Pair { a: 1, b: 2 }; print(pair.first(p));";
    gives("sub_folder", &main_of("import pair;\n", made), below, "1");
}

#[test]
fn a_function_on_the_name_of_a_list_or_a_map_is_the_one_of_std() {
    let list = "let mut v: Vec<i64> = vec_new(); v = vec_push(v, 4); v = vec_push(v, 5); print(CALL + other.t());";
    let map = "let mut m: map<i64, i64> = {}; m.insert(1, 2); print(CALL + other.t());";
    let rows = [
        ("list", "vec", list, "Vec.len(v)", "vec_len(v: Vec)", "2"),
        (
            "element",
            "vec",
            list,
            "Vec.get(v, 0)",
            "vec_get(v: Vec, i: i64)",
            "4",
        ),
        ("map", "map", map, "Map.len(m)", "map_len(v: Map)", "1"),
    ];
    for (row, std, body, call, own, want) in rows {
        let main = main_of(
            &format!("import std.{std};\nimport other;\n"),
            &body.replace("CALL", call),
        );
        for word in ["", "pub "] {
            let other = format!(
                "import std.{std};\n{word}fn {own} -> i64 {{ return 99; }}\npub fn t() -> i64 {{ return 0; }}\n"
            );
            let row = format!("static_{row}_{}", word.trim());
            gives(&row, &main, &[("other", &other)], want);
        }
    }
}
