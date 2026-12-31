// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An item without `pub` belongs to its file: a constant or an alias hides none that another
//! import gives out, in a build and in `mindc test`, and each use of a private item of another
//! file gets the warning `private_item`.
//!
//! Mutants, each one turns its test red: `SourceSpelling::is_pub` that is always true;
//! `owned_consts::keep_given` that keeps all; `imported_alias` for each type;
//! `resolve_typecheck_imports` without the item; `private_items::check` that returns at once;
//! `asked` that is not kept (the second call); `open_for_check` that opens nothing; the enum of a
//! variant that is asked for as a call; `kept_by_all` that gives one of several files;
//! `built_in_of_several` that is always false, in `bare_select` and in `unmeant_fns`;
//! `program_names::outside` that is always empty.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, both, gives, lacks, refused, said, tested, warned};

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
        "private_item",
        "`max` of `side`",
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
        (
            "beside_private_alias",
            "let x: W = 3; print(x);",
            "`W` of `a`",
        ),
        (
            "beside_private_record",
            "let v = V { x: 3 }; print(v.x);",
            "`V` of `a`",
        ),
        ("beside_private_function", "print(w(3));", "`w` of `a`"),
    ] {
        let main = main_of("import a;\n", body);
        gives(row, &main, &[("a", own)], "3");
        warned(row, &main, &[("a", own)], "private_item", said);
    }
}

/// A call that only a function without `pub` of another file takes keeps the value that it had in
/// 0.10.8, with the warning, in `mindc check`, `mindc test` and both builds: also the second call, a
/// name that the runtime has since then, and a call that the function of std does not take.
#[test]
fn a_lone_function_without_pub_keeps_its_calls() {
    let hid = "fn hid(n: i64) -> i64 { return n + 40; }\n";
    let late = "fn vec_free(v: i64) -> i64 { return v - 6; }\n\
                fn vec_zeroed(n: i64) -> i64 { return n + 1; }\n\
                pub fn k() -> i64 { return vec_free(vec_zeroed(6)); }\n";
    let list = "import std.vec;\nfn f() -> i64 { let v: Vec = vec_push(vec_new(), 4); return v.free(); }\n";
    let descriptor = "fn f() -> i64 { let n: i64 = is_dir_fd(3, 4); return n; }\n";
    let count = "fn vec_len(v: i64) -> i64 { return v + 40; }\n";
    let rows = [
        ("once", "", "hid(1)", "hid", hid, 41, true),
        ("twice", "", "hid(1) + hid(2)", "hid", hid, 83, true),
        (
            "late",
            "",
            "vec_free(vec_zeroed(6))",
            "vec_free",
            late,
            1,
            true,
        ),
        (
            "late_beside_std",
            "import std.vec;\n",
            "vec_free(vec_zeroed(6))",
            "vec_zeroed",
            late,
            1,
            true,
        ),
        (
            "late_method",
            list,
            "f()",
            "vec_free",
            "fn vec_free(v: i64) -> i64 { return 77; }\n",
            77,
            false,
        ),
        (
            "other_count_than_std",
            "import std.sha256;\n",
            "sha256(3)",
            "sha256",
            "fn sha256(v: i64) -> i64 { return v + 40; }\n",
            43,
            true,
        ),
        (
            "other_count_than_the_runtime",
            descriptor,
            "(f() as i64)",
            "is_dir_fd",
            "fn is_dir_fd(a: i64, b: i64) -> i64 { return a * 10 + b; }\n",
            34,
            true,
        ),
        (
            "number_for_a_list",
            "",
            "vec_len(3)",
            "vec_len",
            count,
            43,
            true,
        ),
    ];
    for (row, head, call, name, side, want, native) in rows {
        let files: Files = &[("a", side)];
        let main = main_of(&format!("import a;\n{head}"), &format!("print({call});"));
        let row = format!("lone_{row}");
        let check = if native { both } else { gives };
        check(&row, &main, files, &want.to_string());
        let said = format!("`{name}` of `a` has no `pub`");
        warned(&row, &main, files, "private_item", &said);
        let test = format!("import a;\n{head}#[test]\nfn t() {{ assert {call} == {want}; }}\n");
        tested(&format!("{row}_test"), &test, files, 1);
    }
    // The function of the file itself, without `pub` and with another count than the one of std.
    let own = "import std.json;\nfn push(x: i64) -> i64 { return x + 3; }\n";
    both(
        "own_other_count",
        &main_of(own, "print(push(4));"),
        &[],
        "7",
    );
    warned(
        "own_other_count",
        &main_of(own, "print(push(4));"),
        &[],
        "",
        "",
    );
    // The call that std takes means std, and nothing is said.
    let body = "let v: array<i64> = [1, 2, 3]; print(vec_len(v));";
    let main = main_of("import a;\n", body);
    gives("lone_not_meant", &main, &[("a", count)], "3");
    warned("lone_not_meant", &main, &[("a", count)], "", "");
}

/// `Option::Some(3)` stands as a call, and `Option` in it is a type: a function without `pub` of
/// another file with that name is not in its way, whether one file has it or two.
#[test]
fn a_function_with_the_name_of_an_enum_is_not_asked_for_a_variant() {
    let side = |g: &str, n: i64| {
        format!(
            "fn Option(n: i64) -> i64 {{ return n + {n}; }}\npub fn {g}() -> i64 {{ return Option(1); }}\n"
        )
    };
    let (a, b) = (side("g", 40), side("h", 50));
    let made = "let o: Option<i64> = Option::Some(3); print(o.unwrap_or(9)); print(g());";
    let files: Files = &[("a", &a)];
    let one = main_of("import a;\n", made);
    gives("enum_name_one", &one, files, "3 41");
    warned("enum_name_one", &one, files, "", "");
    let files: Files = &[("a", &a), ("b", &b)];
    let two = main_of(BOTH, &format!("{made} print(h());"));
    gives("enum_name_two", &two, files, "3 41 51");
    warned("enum_name_two", &two, files, "", "");
}

/// Two files have the function and neither gives it out: no call of another file means one of them,
/// also as a method, and the message names both.
#[test]
fn a_function_without_pub_in_two_files_takes_no_call() {
    let hid = |n: i64| format!("fn hid(x: i64) -> i64 {{ return x + {n}; }}\n");
    let (a, b) = (hid(1), hid(2));
    let main = main_of(BOTH, "print(hid(1));");
    let said = "`hid` has no `pub` in `a` and `b`";
    refused(
        "two_files_call",
        &main,
        &[("a", &a), ("b", &b)],
        "E2003",
        said,
    );
    let list = "pub struct List { n: i64 }\npub fn mk() -> List { return List { n: 4 }; }\n\
                fn list_add(l: List, x: i64) -> i64 { return l.n + x; }\n";
    let other = "fn list_add(l: i64, x: i64) -> i64 { return l - x; }\n";
    let main = main_of(BOTH, "let l = a.mk(); print(l.add(3));");
    let said = "`list_add` has no `pub` in `a` and `b`";
    refused(
        "two_files_method",
        &main,
        &[("a", list), ("b", other)],
        "E2003",
        said,
    );
}

/// Two files with an equal function of a built-in name: the call of a third one is the built-in in
/// both back ends. The check, the selection and the linkage asked three questions, and the MLIR
/// build called a symbol that both files gave out.
#[test]
fn a_built_in_beside_two_equal_functions_without_pub_is_the_built_in() {
    for (name, params, call, want) in [
        ("max", "a: i64, b: i64", "max(9, 2)", "9 3"),
        ("min", "a: i64, b: i64", "min(9, 2)", "2 3"),
        ("abs", "a: i64", "abs(0 - 4)", "4 3"),
    ] {
        let own = |n: i64| {
            format!(
                "fn {name}({params}) -> i64 {{ return 1000; }}\n\
                 pub fn k{n}() -> i64 {{ return {n}; }}\n"
            )
        };
        let (a, b) = (own(1), own(2));
        let main = main_of("", &format!("print({call}); print(3);"));
        let row = format!("built_in_{name}");
        gives(&row, &main, &[("a", &a), ("b", &b)], want);
    }
}

/// A file that imports one of the two files alone means the function of that one, as in 0.10.8: the
/// check names it, and the native image has its value. The MLIR build refuses the call by name.
#[test]
fn an_import_of_one_file_alone_names_its_function() {
    let own = |n: i64| format!("fn max(a: i64, b: i64) -> i64 {{ return {n}; }}\n");
    let (a, b) = (own(1000), own(7));
    let files: Files = &[("a", &a), ("b", &b)];
    let main = main_of("import a;\n", "print(max(9, 2));");
    let row = "built_in_import_of_one";
    warned(row, &main, files, "private_item", "`max` of `a`");
    let [_, (_, mlir), (_, native)] = said(row, &main, files);
    assert!(mlir.contains("E2003"), "{mlir}");
    let exe = common::scratch_dir("name_rows")
        .join(row)
        .join("native.bin");
    let ran = std::process::Command::new(exe).output();
    let ran = ran.unwrap_or_else(|e| panic!("{e}\n{native}"));
    assert_eq!(String::from_utf8_lossy(&ran.stdout).trim(), "1000");
}

/// One other file has a function of a built-in name and nobody imports it: the type check and the MLIR
/// build mean that function, and a native image does not hold its file. It ran the built-in there, so
/// one program gave two values. The native build refuses the call by name.
#[test]
fn a_built_in_beside_one_function_that_nobody_imports_is_refused_by_native() {
    let key = "scope.private_function_name";
    for (name, params, call, want) in [
        ("max", "a: i64, b: i64", "max(9, 2)", "9"),
        ("min", "a: i64, b: i64", "min(9, 2)", "2"),
        ("abs", "a: i64", "abs(0 - 4)", "4"),
        ("pow", "a: i64, b: i64", "pow(2, 3)", "8"),
        ("gcd", "a: i64, b: i64", "gcd(9, 6)", "3"),
    ] {
        let main = main_of("", &format!("print({call});"));
        for shown in ["", "pub "] {
            let one = format!("{shown}fn {name}({params}) -> i64 {{ return 1000; }}\n");
            let row = format!("left_out_{name}_{}", shown.trim());
            lacks(&row, &main, &[("n1", &one)], "1000", key);
        }
        // The control: the file beside it has a function of another name.
        let other = "pub fn other(a: i64) -> i64 { return a; }\n";
        let row = format!("left_out_{name}_control");
        both(&row, &main, &[("n1", other)], want);
    }
}

/// The file imports a std module that has the function: every route takes that one, whatever a file
/// has that nobody imports.
#[test]
fn a_function_of_an_imported_std_module_is_no_function_of_a_file_beside_it() {
    for (name, params, value, call, want) in [
        ("floor", "p0: i64", "i64", "floor(2.5)", "2"),
        ("pow", "a: f64, b: f64", "f64", "pow(2.0, 3.0)", "8"),
    ] {
        for shown in ["", "pub "] {
            let number = if value == "f64" { "1000.0" } else { "1000" };
            let one = format!("{shown}fn {name}({params}) -> {value} {{ return {number}; }}\n");
            let main = main_of("import std.detmath;\n", &format!("print({call} as i64);"));
            let row = format!("std_seen_{name}_{}", shown.trim());
            gives(&row, &main, &[("n1", &one)], want);
            let [_, _, (_, native)] = said(&row, &main, &[("n1", &one)]);
            assert!(!native.contains("scope.private_function_name"), "{native}");
            let test = format!(
                "import std.detmath;\n#[test]\nfn t() {{ assert({call} as i64 == {want}); }}\n"
            );
            tested(&format!("{row}_test"), &test, &[("n1", &one)], 1);
        }
    }
}
