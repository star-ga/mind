// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name means in a project of several files: an item without `pub` hides none, the name of
//! a struct is the one of the module that the file names, and a function on the name of a list or
//! a map of std is the one of std.
//!
//! Mutants, each one turns its test red: `bare_select::drop_private` without `given`;
//! `link_names::hides_private` with the built-in names; `import_paths` without the item;
//! `resolve_import` without the recorded targets; the call in `lower` without `by_type`;
//! `names_apart::check` that returns at once; `Program::gives` in `given_on` that is always true;
//! `with_given` that gives its argument back; `std_struct_schema::meant` without `own_type`;
//! `literal_owner` without the comparison of two records; `unfold` without `literal_owner::write`.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, both, gives, refused, test_refused, tested, warned};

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

/// A std module gives the functions of another one on. A function without `pub` of another file, and
/// one that no import gives, is not in the way of them. Before, the call took that function: no file
/// was written, nothing was removed, and a wrong number came back.
#[test]
fn a_function_of_std_that_a_module_gives_on_is_hidden_by_no_other_file() {
    let std = "import std.fs;\nimport std.fs_text;\nimport std.string;\n";
    let path = "let p: String = \"/no/such/path\\0\";";
    let remove = format!("{path} print(remove_recursive(string_addr(p)));");
    let read = format!("{path} print(dir_vec_len(read_dir(string_addr(p))));");
    let write = "print(write_text(\"/no/such/path/x\", \"t\"));";
    let of_fs = format!("{path} print(exists(string_addr(p)));");
    let rows = [
        (
            "remove_recursive",
            &remove[..],
            "n: i64",
            "i64",
            "n + 40",
            "1",
        ),
        ("read_dir", &read, "n: i64", "i64", "n + 40", "1"),
        (
            "write_text",
            write,
            "p: String, t: String",
            "bool",
            "true",
            "\"a\", \"b\"",
        ),
        ("exists", &of_fs, "n: i64", "i64", "n + 40", "1"),
    ];
    for (name, body, params, result, value, args) in rows {
        let show = if result == "bool" {
            "if own { return 41; } return 0;"
        } else {
            "return own;"
        };
        let side = |word: &str| {
            format!(
                "{word}fn {name}({params}) -> {result} {{ return {value}; }}\n\
                 pub fn g{name}() -> i64 {{ let own = {name}({args}); {show} }}\n"
            )
        };
        let private = side("");
        let main = main_of(
            &format!("{std}import a;\n"),
            &format!("{body} print(a.g{name}());"),
        );
        gives(
            &format!("std_{name}_beside_private"),
            &main,
            &[("a", &private)],
            "0 41",
        );
        warned(
            &format!("std_{name}_beside_private"),
            &main,
            &[("a", &private)],
            "",
            "",
        );
        let alone = main_of(std, body);
        for (row, word) in [("private", ""), ("pub", "pub ")] {
            let row = format!("std_{name}_beside_{row}_of_no_import");
            gives(&row, &alone, &[("a", &side(word))], "0");
        }
        let two = format!("{std}import a;\nimport b;\n");
        let other = private
            .replace("40", "50")
            .replace("41", "51")
            .replace("true", "false");
        let other = other
            .replace(&format!("g{name}"), "h")
            .replace("return 0;", "return 51;");
        let main = main_of(&two, &format!("{body} print(a.g{name}()); print(b.h());"));
        let files: Files = &[("a", &private), ("b", &other)];
        gives(
            &format!("std_{name}_beside_two_private"),
            &main,
            files,
            "0 41 51",
        );
        // The file that defines the name means its own, and `fs.f()` beside it means std (`fs_text.f()` for `write_text`).
        let own = format!("{std}fn {name}({params}) -> {result} {{ return {value}; }}\n");
        let show = if result == "bool" { "1" } else { "41" };
        both(
            &format!("own_{name}"),
            &main_of(&own, &format!("print({name}({args}));")),
            &[],
            show,
        );
        let module = if name == "write_text" {
            "fs_text"
        } else {
            "fs"
        };
        let word = body.replacen(&format!("{name}("), &format!("{module}.{name}("), 1);
        let main = main_of(&own, &format!("{word} print({name}({args}));"));
        gives(
            &format!("own_{name}_beside_word"),
            &main,
            &[],
            &format!("0 {show}"),
        );
    }
    // `mindc test` means the same functions, also where nothing uses what std.string gives on. A test
    // run removes no file: the function of std is refused by its name, and its folder stands.
    let run = |test: &str| {
        format!("{std}import a;\nfn main() -> i64 {{ return 0; }}\n#[test]\nfn t() {{ {test} }}\n")
    };
    let private = "fn remove_recursive(n: i64) -> i64 { return n + 40; }\n\
                   pub fn gremove_recursive() -> i64 { return remove_recursive(1); }\n";
    let files: Files = &[("a", private)];
    tested(
        "own_test_run",
        &run("assert a.gremove_recursive() == 41;"),
        files,
        1,
    );
    let removes = run(&format!(
        "{path} assert remove_recursive(string_addr(p)) == 0;"
    ));
    let said = "`remove_recursive` of std.fs removes files";
    test_refused("std_test_run", &removes, files, said);
    // A `pub` function of an import stands before std, as each function of the program.
    let main = main_of("import std.fs;\nimport a;\n", "print(remove_recursive(2));");
    let shown = "pub fn remove_recursive(n: i64) -> i64 { return n + 40; }\n";
    both("std_beside_pub", &main, &[("a", shown)], "42");
}

/// A binding hides a name from its place on, in its function: not in its own value, not in another
/// function of the block. A constant is no function.
#[test]
fn a_binding_hides_a_function_of_std_only_behind_it() {
    let std = "import std.fs;\nimport std.string;\n";
    let path = "let p: String = \"/no/such/path\\0\";";
    let same = format!(
        "{path} let remove_recursive = remove_recursive(string_addr(p)); print(remove_recursive);"
    );
    gives("let_of_the_name", &main_of(std, &same), &[], "0");
    let places = "let string_from_f64_places = string_from_f64_places(1.5, 1); print(string_from_f64_places);";
    both(
        "let_of_a_text",
        &main_of("import std.string_f64;\n", places),
        &[],
        "1.5",
    );
    let block = format!(
        "{std}module m {{\npub fn a() -> i64 {{ let read_dir: i64 = 3; return read_dir; }}\n\
         pub fn b() -> i64 {{ {path} return dir_vec_len(read_dir(string_addr(p))); }}\n}}\n"
    );
    gives(
        "let_in_another_function",
        &main_of(&block, "print(b()); print(a());"),
        &[],
        "0 3",
    );
    let call = format!("{path} print(remove_recursive(string_addr(p)));");
    let constant =
        "const remove_recursive: i64 = 5;\npub fn g() -> i64 { return remove_recursive; }\n";
    let main = main_of(
        &format!("{std}import a;\n"),
        &format!("{call} print(a.g());"),
    );
    gives("const_of_another_file", &main, &[("a", constant)], "0 5");
    gives(
        "const_of_no_import",
        &main_of(std, &call),
        &[("a", constant)],
        "0",
    );
    let own = format!("{std}const remove_recursive: i64 = 5;\n");
    gives("const_of_the_file", &main_of(&own, &call), &[], "0");
}

/// A function without `pub` of another file on a built-in name has its calls here, as in 0.10.8, with
/// a warning: another number for the same program has to be said.
#[test]
fn a_private_function_on_a_built_in_name_keeps_its_calls() {
    for (name, params, args) in [
        ("max", "a: i64, b: i64", "9, 2"),
        ("pow", "a: i64, b: i64", "9, 2"),
        ("abs", "a: i64", "0 - 9"),
        ("min", "a: i64, b: i64", "9, 2"),
        ("gcd", "a: i64, b: i64", "9, 6"),
        ("clamp", "a: i64, b: i64, c: i64", "9, 2, 4"),
        ("floor", "a: i64", "4"),
        ("sum", "a: i64", "4"),
        ("matmul", "a: i64, b: i64", "9, 2"),
    ] {
        let one = format!(
            "fn {name}({params}) -> i64 {{ return 1000; }}\npub fn g() -> i64 {{ return {name}({args}); }}\n"
        );
        let side: Files = &[("side", &one)];
        let call = format!("print({name}({args}));");
        // shortcut: only MLIR has the function of a file that nobody imports, release 0.11 none.
        let (row, main) = (format!("private_{name}"), main_of("import side;\n", &call));
        gives(&row, &main, side, "1000");
        warned(&row, &main, side, "private_item", name);
        let own = main_of("import side;\n", "print(side.g());");
        gives(&format!("private_{name}_in_its_file"), &own, side, "1000");
    }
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
    // A written type asks more than a literal: the `Pair` of `zed` can come to this file too.
    let typed = main_of(&item, "let p = side.mk(); let q: Pair = p; print(q.a);");
    let two = "`side.Pair` and `zed.Pair`";
    refused("item_import_type", &typed, files, "E2002", two);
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

/// Two imports give a `T`, and the fields of a literal fit one of them: that one is made, whatever
/// the order of the imports is. The place that takes it sees its module.
#[test]
fn a_literal_names_the_record_that_its_fields_fit() {
    let of = |fields: &str, end: &str, name: &str| {
        format!("pub struct T {{ {fields} }}\npub fn {name}(t: T) -> i64 {{ return t.{end}; }}\n")
    };
    let (p, qr) = (of("p: i64", "p", "fp"), of("q: i64, r: i64", "r", "fr"));
    let made = "let t = T { r: 41, q: 7 }; let u = T { p: 5 };";
    let read = "print(t.q); print(t.r); print(u.p); print(fr(t)); print(fp(u));";
    for (way, imports) in [
        ("first", "import a;\nimport c;\n"),
        ("last", "import c;\nimport a;\n"),
    ] {
        let files: Files = &[("a", &p), ("c", &qr)];
        let row = |name: &str| format!("fields_{name}_{way}");
        let main = main_of(imports, &format!("{made} {read}"));
        gives(&row("fit"), &main, files, "7 41 5 41 5");
        let test = format!("{imports}#[test]\nfn reads() {{ {made} assert t.r + u.p == 46; }}\n");
        tested(&row("test_run"), &test, files, 1);
        // Only the record without `pub` has these fields.
        let hidden = qr.replace("pub struct", "struct");
        let one = main_of(imports, "let t = T { q: 7, r: 41 }; print(t.r);");
        gives(&row("private"), &one, &[("a", &p), ("c", &hidden)], "41");
        let list = "let v = [T { q: 1, r: 2 }, T { q: 3, r: 4 }]; print(v[1].r);";
        gives(&row("list"), &main_of(imports, list), files, "4");
        // The words of the place, as for `c.T { .. }`.
        let other = main_of(imports, "print(fp(T { q: 7, r: 41 }));");
        warned(
            &row("other"),
            &other,
            files,
            "narrowing",
            "this is the type `c.T`",
        );
        // One layout in both: each of the two is the same record.
        let same = of("q: i64, r: i64", "q", "fp");
        let files: Files = &[("a", &same), ("c", &qr)];
        let main = main_of(
            imports,
            "let t = T { q: 7, r: 41 }; print(fp(t) * 100 + fr(t));",
        );
        gives(&row("same"), &main, files, "741");
        // `c` gives out the record of `a`: its own module is written, for an alias makes no literal.
        let alias = "import a;\npub type T = a.T;\n";
        let (near, far) = (of("q: i64, r: i64", "r", "fr"), of("p: i64", "p", "fp"));
        let files: Files = &[("a", &near), ("c", alias), ("d", &far)];
        for (name, more) in [("alias", ""), ("alias_beside", "import d;\n")] {
            let main = main_of(&format!("{more}{imports}"), "print(fr(T { q: 7, r: 41 }));");
            gives(&row(name), &main, files, "41");
        }

        let said = "ambiguous bare type `T`";
        for (name, fields) in [("turned", "r: i64, q: i64"), ("type", "q: i64, r: u8")] {
            let other = of(fields, "q", "fp");
            let files: Files = &[("a", &other), ("c", &qr)];
            let main = main_of(imports, "let t = T { q: 7, r: 41 }; print(t.q);");
            refused(&row(name), &main, files, "E2002", said);
        }
        let files: Files = &[("a", &p), ("c", &qr)];
        for (name, body) in [
            ("missing", "let t = T { r: 41 }; print(t.r);"),
            ("unknown", "let t = T { p: 5, z: 1 }; print(t.p);"),
            ("written_type", "let t: T = T { p: 5 }; print(t.p);"),
        ] {
            refused(&row(name), &main_of(imports, body), files, "E2002", said);
        }
    }
}

/// A record pattern names the struct that the literal and the type of the file name.
#[test]
fn a_record_pattern_names_the_struct_that_the_file_means() {
    let of = |word: &str, fields: &str| format!("{word}struct S {{ {fields} }}\n");
    let made = "let s = S { n: 5, w: 6 };";
    let arms = "S { n: 1, w } => w, S { n, w } if n > 9 => 1, S { n, w } => n * 10 + w,";
    let match_s = format!("match s {{ {arms} }}");
    let bodies = [
        ("match", String::new(), format!("{made} print({match_s});")),
        ("let", String::new(), format!("{made} let S {{ n, w }} = s; print(n * 10 + w);")),
        (
            "parameter",
            format!("fn g(s: S) -> i64 {{ return {match_s}; }}\n"),
            "print(g(S { n: 5, w: 6 }));".to_string(),
        ),
        (
            "nested",
            "struct T { s: S }\n".to_string(),
            "let t = T { s: S { n: 5, w: 6 } }; print(match t { T { s: S { n, w } } => n * 10 + w });"
                .to_string(),
        ),
    ];
    let (a, b) = (of("pub ", "n: i64, w: i64"), of("pub ", "w: i64, n: i64"));
    let (hidden, wide) = (
        of("", "w: i64, n: i64") + "pub fn z() -> i64 { return 1; }\n",
        of("pub ", "q: i64, w: i64, n: i64"),
    );
    let rows = [
        ("item", "use a.S;\nimport b;\n", &b),
        ("item_last", "import b;\nuse a.S;\n", &b),
        ("item_wide", "use a.S;\nimport b;\n", &wide),
        ("hidden", "import a;\nimport b;\n", &hidden),
        ("hidden_first", "import b;\nimport a;\n", &hidden),
        ("not_imported", "import a;\n", &b),
    ];
    for (row, imports, b) in rows {
        for (place, head, body) in &bodies {
            let main = main_of(&format!("{imports}{head}"), body);
            let files: Files = &[("a", &a), ("b", b)];
            let name = format!("pattern_{row}_{place}");
            // These two write `S` as a type: the `S` of `b` can come to this file too.
            match row.starts_with("item") && ["parameter", "nested"].contains(place) {
                true => refused(&name, &main, files, "E2002", "`a.S` and `b.S`"),
                false => gives(&name, &main, files, "56"),
            }
        }
    }
    let text = format!(
        "use a.S;\nimport b;\n#[test]\nfn reads() {{ {made} assert ({match_s}) == 56; }}\n"
    );
    tested("pattern_test_run", &text, &[("a", &a), ("b", &b)], 1);
    // A value of the other struct stays refused.
    let b = format!("{b}pub fn mk() -> S {{ return S {{ n: 5, w: 6 }}; }}\n");
    let body = format!("let s = b.mk(); print({match_s});");
    let main = main_of("use a.S;\nimport b;\n", &body);
    let files: Files = &[("a", &a), ("b", &b)];
    refused("pattern_other", &main, files, "E2001", "another struct");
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

/// `S` is the `pub` struct of `b` here, so a value of the private `S` of `a`, whose fields stand in
/// another order, has no place of that type.
#[test]
fn a_value_of_a_private_struct_is_no_value_of_the_pub_one() {
    let files: Files = &[
        (
            "a",
            "struct S { n: i64, w: i64 }\npub fn mka() -> S { return S { n: 1, w: 2 }; }\n",
        ),
        (
            "b",
            "pub struct S { w: i64, n: i64 }\npub fn mkb() -> S { return S { n: 3, w: 4 }; }\n",
        ),
    ];
    let head = "import a;\nimport b;\nfn f(s: S) -> i64 { return s.n * 10 + s.w; }\n";
    let said = "expected the type `b.S` here, and this is the type `a.S`";
    for (row, body) in [
        ("let", "let z: S = a.mka(); print(z.n * 10 + z.w);"),
        ("argument", "print(f(a.mka()));"),
    ] {
        let row = format!("private_struct_{row}");
        refused(&row, &main_of(head, body), files, "E2001", said);
    }
    let right = "let z: S = b.mkb(); let p = a.mka(); print(f(z)); print(p.n * 10 + p.w);";
    gives(
        "private_struct_right",
        &main_of(head, right),
        files,
        "34 12",
    );
}

/// The struct or the alias of the file itself is meant, whatever two imports hold.
#[test]
fn a_type_of_the_file_goes_before_the_types_of_two_imports() {
    let of = |word: &str, fields: &str, end: &str| {
        format!("{word}struct S {{ {fields} }}\npub fn {end}() -> i64 {{ return 1; }}\n")
    };
    let both = "import a;\nimport b;\n";
    let own = "struct S { k: i64, n: i64 }\n";
    let made = "let s = S { n: 6, k: 5 };";
    let shown = "print(s.k * 10 + s.n);";
    let typed = made.replace("let s", "let s: S");
    for word in ["", "pub "] {
        let (a, b) = (
            of(word, "n: i64, w: i64", "z"),
            of(word, "w: i64, n: i64", "y"),
        );
        let files: Files = &[("a", &a), ("b", &b)];
        let way = word.trim();
        let row = |name: &str| format!("own_{name}_{way}");
        let literal = main_of(&format!("{both}{own}"), &format!("{made} {shown}"));
        gives(&row("literal"), &literal, files, "56");
        let open = literal.replace("struct S", "pub struct S");
        gives(&row("literal_pub"), &open, files, "56");
        let written = main_of(&format!("{both}{own}"), &format!("{typed} {shown}"));
        gives(&row("type"), &written, files, "56");
        let taken = format!("{both}{own}fn g(s: S) -> i64 {{ return s.k * 10 + s.n; }}\n");
        gives(
            &row("parameter"),
            &main_of(&taken, "print(g(S { n: 6, k: 5 }));"),
            files,
            "56",
        );
        let matched = format!("{made} print(match s {{ S {{ n, k }} => k * 10 + n }});");
        gives(
            &row("pattern"),
            &main_of(&format!("{both}{own}"), &matched),
            files,
            "56",
        );
        let mid = format!("{both}{own}pub fn m() -> i64 {{ {made} return s.k * 10 + s.n; }}\n");
        let deep: Files = &[("a", &a), ("b", &b), ("mid", &mid)];
        gives(
            &row("imported_file"),
            &main_of("import mid;\n", "print(mid.m());"),
            deep,
            "56",
        );
        let alias = main_of(
            &format!("{both}type S = i64;\n"),
            "let s: S = 56; print(s);",
        );
        gives(&row("alias"), &alias, files, "56");

        // With no `S` of its own the file must say which one it means.
        let none = main_of(both, "let s = S { n: 5, w: 6 }; print(s.n);");
        refused(
            &row("none"),
            &none,
            files,
            "E2002",
            "ambiguous bare type `S`",
        );
        let none = main_of(&format!("{both}fn g(s: S) -> i64 {{ return s.n; }}\n"), "");
        refused(
            &row("none_type"),
            &none,
            files,
            "E2002",
            "ambiguous bare type `S`",
        );
    }
}
