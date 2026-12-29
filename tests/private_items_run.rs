// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An item without `pub` belongs to its file: a constant or an alias hides none that another
//! import gives out, in a build and in `mindc test`, and each use of a private item of another
//! file gets the warning `private_item`.
//!
//! Mutants, each one turns its test red: `SourceSpelling::is_pub` that is always true;
//! `owned_consts::keep_given` that keeps all; `imported_alias` for each type;
//! `resolve_typecheck_imports` without the item; `private_items::check` that returns at once.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused, tested, warned};

fn main_of(imports: &str, body: &str) -> String {
    format!("{imports}fn main() -> i64 {{ {body} return 0; }}\n")
}

const BOTH: &str = "import a;\nimport b;\n";

#[test]
fn a_constant_without_pub_hides_none() {
    let own = "const K: i64 = 1;\npub fn g() -> i64 { return K; }\n";
    let rows = [
        (
            "number",
            BOTH,
            "print(K); print(a.g());",
            "pub const K: i64 = 2;",
            "2 1",
        ),
        (
            "item",
            "import a;\nuse b.K;\n",
            "print(K); print(a.g());",
            "pub const K: i64 = 2;",
            "2 1",
        ),
        (
            "float",
            BOTH,
            "print((K * 2.0) as i64);",
            "pub const K: f64 = 2.5;",
            "5",
        ),
        (
            "narrow",
            BOTH,
            "print((K as i64) + 100); print(K / 7);",
            "pub const K: u8 = 200;",
            "300 28",
        ),
        (
            "text",
            BOTH,
            "print(K);",
            "pub const K: string = \"x\";",
            "x",
        ),
        (
            "list",
            BOTH,
            "print(K[1]);",
            "pub const K: [i64; 2] = [5, 6];",
            "6",
        ),
        (
            "of_const",
            BOTH,
            "print(M + a.g());",
            "pub const K: i64 = 2;",
            "4",
        ),
    ];
    for (row, imports, body, given, want) in rows {
        let top = if row == "of_const" {
            "const M: i64 = K + 1;\n"
        } else {
            ""
        };
        let main = main_of(&format!("{imports}{top}"), body);
        let files: Files = &[("a", own), ("b", given)];
        gives(&format!("const_{row}"), &main, files, want);
        warned(&format!("const_{row}"), &main, files, "", "");
    }
    // The file reads the private one of its import, and a third file the `pub` one of another.
    let third: Files = &[
        ("a", "const K: i64 = 7;\npub fn g() -> i64 { return K; }\n"),
        ("b", "pub const K: f64 = 2.5;\n"),
        ("c", "import b;\npub fn h() -> i64 { return K as i64; }\n"),
    ];
    let main = main_of("import a;\nimport c;\n", "print(K); print(c.h());");
    gives("const_of_each_reader", &main, third, "7 2");
    warned(
        "const_of_each_reader",
        &main,
        third,
        "private_item",
        "`K` of `a`",
    );
    let two = |word: &str| format!("{word}const K: i64 = 2;\npub fn h() -> i64 {{ return K; }}\n");
    let main = main_of(BOTH, "print(K);");
    let said = "unknown identifier `K`";
    let (own, other) = (two(""), two("").replace('2', "3"));
    refused(
        "const_two_private",
        &main,
        &[("a", &own), ("b", &other)],
        "E2002",
        said,
    );
    let (own, other) = (two("pub "), two("pub ").replace('2', "3"));
    refused(
        "const_two_pub",
        &main,
        &[("a", &own), ("b", &other)],
        "E2002",
        said,
    );
}

#[test]
fn an_alias_without_pub_hides_none() {
    let enums =
        "print(E::B as i64); let e = E::C; print(match e { E::A => 1, E::B => 2, E::C => 3 });";
    let given = "pub enum E { A, B, C }\n";
    let rows = [
        (
            "alias",
            "let x: W = 5; print((x - 10) as i64); print(a.g());",
            "type W = u64;\npub fn g() -> i64 { let k: W = 3; return k as i64; }\n",
            "pub type W = i64;\n",
            "-5 3",
        ),
        (
            "struct",
            "let s = S { x: 1, y: 2 }; print(s.x * 10 + s.y); print(a.g());",
            "struct Q { y: i64, x: i64 }\ntype S = Q;\npub fn g() -> i64 { let s = S { x: 3, y: 4 }; return s.x; }\n",
            "pub struct S { x: i64, y: i64 }\n",
            "12 3",
        ),
        (
            "enum",
            enums,
            "enum Z { P, Q }\ntype E = Z;\npub fn g() -> i64 { return E::Q as i64; }\n",
            given,
            "1 3",
        ),
        (
            "enum_beside_number",
            enums,
            "type E = i64;\npub fn g() -> i64 { let e: E = 4; return e; }\n",
            given,
            "1 3",
        ),
        (
            "payload",
            "let e = E::A(5); print(match e { E::A(x) => x, E::B => 0 }); print(a.g());",
            "enum Z { P, Q(i64) }\ntype E = Z;\npub fn g() -> i64 { let z = E::Q(4); return match z { E::P => 0, E::Q(k) => k }; }\n",
            "pub enum E { A(i64), B }\n",
            "5 4",
        ),
    ];
    for (row, body, private, given, want) in rows {
        let files: Files = &[("a", private), ("b", given)];
        let row = format!("alias_beside_{row}");
        gives(&row, &main_of(BOTH, body), files, want);
        warned(&row, &main_of(BOTH, body), files, "", "");
    }
    // Also where nobody imports the file of the alias.
    let files: Files = &[("a", "enum Z { P, Q }\ntype E = Z;\n"), ("b", given)];
    gives(
        "alias_of_no_import",
        &main_of("import b;\n", enums),
        files,
        "1 3",
    );
    let two: Files = &[("a", "pub type W = u64;\n"), ("b", "pub type W = i64;\n")];
    let main = main_of(BOTH, "let x: W = 5; print(x as i64);");
    refused(
        "alias_two_pub",
        &main,
        two,
        "E2002",
        "ambiguous bare type `W`",
    );
}

#[test]
fn a_test_run_reads_the_same_names() {
    let files: Files = &[
        (
            "a",
            "const K: i64 = 1;\npub struct S { x: i64, y: i64 }\npub fn first(s: S) -> i64 { return s.x + K; }\n",
        ),
        (
            "b",
            "pub const K: i64 = 2;\npub struct S { y: i64, x: i64 }\n",
        ),
    ];
    let main = "use a.S;\nimport a;\nimport b;\nfn main() -> i64 { return 0; }\n\
                #[test]\nfn t_const() { assert K == 2; }\n\
                #[test]\nfn t_item() { let s = S { x: 5, y: 6 }; assert a.first(s) == 6; }\n";
    tested("test_run", main, files, 2);
}

#[test]
fn a_use_of_an_item_without_pub_is_named() {
    let side = |word: &str| {
        format!(
            "{word}fn hid(x: i64) -> i64 {{ return x + 1; }}\n{word}struct S {{ x: i64 }}\n\
             {word}enum E {{ A, B }}\n{word}const HID: i64 = 8;\n{word}type W = i64;\n\
             pub fn g() -> i64 {{ return 5; }}\npub fn mk() -> S {{ return S {{ x: 6 }}; }}\n\
             pub fn some() -> E {{ return E::B; }}\n"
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
        ("const", "print(HID);", "`HID` of `side`", "8"),
        (
            "const_by_module",
            "print(side.HID);",
            "`HID` of `side`",
            "8",
        ),
        ("alias", "let x: W = 3; print(x);", "`W` of `side`", "3"),
        (
            "type",
            "let s: S = side.mk(); print(s.x);",
            "`S` of `side`",
            "6",
        ),
        (
            "pattern",
            "print(match side.some() { E::A => 1, E::B => 2 });",
            "`E` of `side`",
            "2",
        ),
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
    let block = format!(
        "module m {{ const K: i64 = 3; type W = i64; }}\n{}",
        main_of("", "let x: W = 4; print(K + x);")
    );
    gives("private_const_of_block", &block, &[], "7");
    for name in ["K", "W"] {
        let said = format!("`{name}` has no `pub`");
        warned("private_const_of_block", &block, &[], "private_item", &said);
    }
    // No import: a name of another file is named too.
    let alone = main_of("", "print(HID);");
    warned(
        "private_of_no_import",
        &alone,
        &[("side", &side(""))],
        "private_item",
        "`HID` of `side`",
    );
    let item = main_of(
        "import side;\nuse other.S;\n",
        "let s = S { x: 4 }; print(s.x);",
    );
    let files: Files = &[("side", &side("")), ("other", "pub struct S { x: i64 }\n")];
    warned("item_of_another", &item, files, "", "");
    let of_language = main_of("import side;\n", "print(max(9, 2));");
    let max =
        "fn max(a: i64, b: i64) -> i64 { return 1000; }\npub fn g() -> i64 { return max(1, 2); }\n";
    warned(
        "name_of_the_language",
        &of_language,
        &[("side", max)],
        "",
        "",
    );
    let local = main_of("import side;\n", "let hid: i64 = 3; print(hid + side.g());");
    warned("own_value", &local, &[("side", &side(""))], "", "");
}

/// A name can be a function in one file and a type in another: a use of the type is no use of the
/// function, and the other way round.
#[test]
fn a_use_of_a_type_is_no_use_of_a_function_with_its_name() {
    let word = "let s: String = \"abc\"; print(s.len + a.g());";
    let go = "pub fn g() -> i64 { return String(4); }\n";
    let function = format!("fn String(x: i64) -> i64 {{ return x + 1; }}\n{go}");
    let constant = "const String: i64 = 5;\npub fn g() -> i64 { return String; }\n";
    for (row, text) in [("function", &function[..]), ("constant", constant)] {
        let main = main_of("import a;\n", word);
        let row = format!("type_beside_{row}");
        gives(&row, &main, &[("a", text)], "8");
        warned(&row, &main, &[("a", text)], "", "");
    }
    // The record `R` of one file, and the private function or constant `R` of another one.
    let shown = "pub struct R { x: i64 }\npub fn mk() -> R { return R { x: 4 }; }\n";
    let main = main_of(BOTH, "let r: R = b.mk(); print(r.x + a.g());");
    let files: Files = &[
        (
            "a",
            "fn R() -> i64 { return 3; }\npub fn g() -> i64 { return R(); }\n",
        ),
        ("b", shown),
    ];
    gives("record_beside_function", &main, files, "7");
    warned("record_beside_function", &main, files, "", "");
    // The twins: a private type and a private function that another file uses keep the warning.
    let own = "type W = i64;\nstruct V { x: i64 }\nfn w(x: i64) -> i64 { return x; }\npub fn g() -> i64 { return 0; }\n";
    for (row, body, said) in [
        ("private_alias", "let x: W = 3; print(x);", "`W` of `a`"),
        (
            "private_record",
            "let v = V { x: 3 }; print(v.x);",
            "`V` of `a`",
        ),
        ("private_function", "print(w(3));", "`w` of `a`"),
    ] {
        let main = main_of("import a;\n", body);
        gives(row, &main, &[("a", own)], "3");
        warned(row, &main, &[("a", own)], "private_item", said);
    }
}
