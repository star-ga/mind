// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An alias belongs to its file. `type T = bool` in one file says nothing about the type parameter,
//! the enum or the record `T` of another one: a signature, a field and a payload that another file
//! writes keep their meaning, in a build and in `mindc test`.
//!
//! Mutants, each one turns a table red: `full_names::of` that finds no alias (each one),
//! `is_far_type` without the type parameters or without the declared types, and `full_names::has`
//! that is always false (the numbers of an enum, and the records of a test run).

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::name_rows::{Files, gives, refused, silent, tested, warned};

/// The targets that an alias `T` has here; the last program has no alias.
const TARGETS: [&str; 7] = ["bool", "u8", "i32", "u64", "f64", "String", ""];

/// Each `(expression, value)` of `values` and `shown` printed by `main`, and each of `values` asserted
/// in a test function too: the test runner has no cast of an enum without numbers.
fn holds(row: &str, setup: &str, values: &[(&str, &str)], shown: &[(&str, &str)], files: Files) {
    for target in TARGETS {
        let alias = match target {
            "" => String::new(),
            target => format!("type T = {target};\n"),
        };
        let all = || values.iter().chain(shown);
        let prints: String = all().map(|(e, _)| format!("print({e}); ")).collect();
        let asserts = values
            .iter()
            .map(|(e, want)| format!("assert ({e}) == {want}; "));
        let asserts: String = asserts.collect();
        let wanted: Vec<&str> = all().map(|(_, want)| *want).collect();
        let main = format!(
            "import a;\n{alias}fn main() -> i64 {{ {setup} {prints}return 0; }}\n\
             #[test]\nfn t_values() {{ {setup} {asserts} }}\n"
        );
        let row = format!("{row}_{}", if target.is_empty() { "none" } else { target });
        gives(&row, &main, files, &wanted.join(" "));
        tested(&row, &main, files, 1);
    }
}

#[test]
fn a_type_parameter_of_another_file_is_no_alias_of_this_one() {
    let a = "pub fn id<T>(x: T) -> T { return x; }\n";
    let values = [
        ("a.id(300) + 300", "600"),
        ("id(70000) + 1", "70001"),
        ("a.id(n) * n", "4900000000"),
        ("a.id(n << 4)", "1120000"),
        ("a.id(n & 65537) + 0", "65536"),
        ("0 - a.id(0 - n)", "70000"),
        ("x * x", "4900000000"),
    ];
    let setup = "let n: i64 = 70000; let x = a.id(70000);";
    holds("far_param", setup, &values, &[], &[("a", a)]);
}

#[test]
fn an_enum_of_another_file_is_no_alias_of_this_one() {
    let a = "pub enum T { A, B, C }\npub struct P { q: T, r: i64 }\n\
             pub fn num(t: T) -> i64 { return t as i64; }\n\
             pub fn last() -> T { return T::C; }\n\
             pub fn some() -> P { return P { q: T::C, r: 1 }; }\n\
             pub fn of(p: P) -> i64 { return p.q as i64; }\n\
             trait Q { fn add(self, x: T) -> i64; }\n\
             impl Q for P { fn add(self, x: T) -> i64 { return (x as i64) + self.r; } }\n";
    let values = [
        ("a.num(2)", "2"),
        ("a.of(P { q: 2, r: 5 })", "2"),
        ("a.of(a.P { q: 2, r: 5 })", "2"),
        ("a.of(w)", "2"),
    ];
    let shown = [
        ("a.num(a.last())", "2"),
        ("a.last() as i64", "2"),
        ("(p.q as i64) + 1", "3"),
        ("a.of(P { q: a.last(), r: 5 })", "2"),
    ];
    let setup = "let p = a.some(); let mut w = P { q: 1, r: 1 }; w.q = 2;";
    holds("far_enum", setup, &values, &shown, &[("a", a)]);
    // `mindc test` has no method of a record of another file, with an alias and without one.
    for target in ["bool", "u8"] {
        let main = format!(
            "import a;\ntype T = {target};\nfn main() -> i64 {{ let p = a.some(); print(p.add(2)); return 0; }}\n"
        );
        gives(&format!("far_method_{target}"), &main, &[("a", a)], "3");
    }
}

#[test]
fn numbers_and_records_of_another_file_are_no_alias_of_this_one() {
    let a = "pub enum T { A = 5, B = 300, C = 70000 }\npub struct P { q: T, r: i64 }\n\
             pub enum E { X(T), Y }\n\
             pub fn some() -> P { return P { q: T::C, r: 1 }; }\n\
             pub fn held() -> E { return E::X(T::C); }\n\
             pub fn out(e: E) -> i64 { match e { E::X(q) => { return q as i64; } E::Y => { return 1; } } }\n";
    let values = [
        ("(p.q as i64) + 1", "70001"),
        ("a.out(a.held())", "70000"),
        ("p.r", "1"),
    ];
    holds("far_number", "let p = a.some();", &values, &[], &[("a", a)]);
    let a = "pub struct T { v: i64, w: i64 }\npub struct P { q: T, r: i64 }\n\
             pub fn mk() -> T { return T { v: 70000, w: 3 }; }\n\
             pub fn some() -> P { return P { q: mk(), r: 1 }; }\n";
    let values = [
        ("a.mk().v + 1", "70001"),
        ("t.v * t.v", "4900000000"),
        ("p.q.w + p.r", "4"),
        ("l.q.v", "70000"),
    ];
    let setup = "let t = a.mk(); let p = a.some(); let l = P { q: a.mk(), r: 2 };";
    holds("far_record", setup, &values, &[], &[("a", a)]);
}

/// A generic function of another file, or of this one.
const ID: &str = "pub fn id<T>(x: T) -> T { return x; }\n";

/// `main` with `head` and `id`, called as `id`, prints 600, 4900000000, 70001, and 8 and 5 for a
/// `bool` and a float, in a build and in `mindc test`, and the check has no word for it.
fn keeps_its_parameter(row: &str, head: &str, id: &str, files: Files) {
    let values = [
        ("300) + 300", 600i64),
        ("n) * n", 4900000000),
        ("n) + 1", 70001),
    ];
    let prints = values.map(|(e, _)| format!("print({id}({e}); "));
    let asserts = values.map(|(e, want)| format!("assert {id}({e} == {want}; "));
    let (prints, asserts) = (prints.concat(), asserts.concat());
    let setup = format!(
        "let n: i64 = 70000; let mut b: i64 = 0; if {id}(n > 5) {{ b = 8; }} \
         let f: f64 = {id}(2.5); let f = (f * 2.0) as i64;"
    );
    let main = format!(
        "{head}fn main() -> i64 {{ {setup} {prints}print(b); print(f); return 0; }}\n\
         #[test]\nfn t_values() {{ {setup} {asserts}assert b == 8; assert f == 5; }}\n"
    );
    gives(row, &main, files, "600 4900000000 70001 8 5");
    tested(row, &main, files, 1);
    silent(row, &main, files, "warning");
}

/// `judge` of each file that writes the name `T` and means an alias of a third file by it, or has
/// one of its own beside it: the third file is imported, or another one passes it on.
fn beside_a_third_file(judge: impl Fn(&str, &str, Files)) {
    let takes = "fn w(x: T) -> i64 { return 1; }\n";
    for target in ["bool", "u8", "i16", "f64"] {
        let private = format!("type T = {target};\npub fn k() -> i64 {{ return 1; }}\n");
        let own = format!("import c;\ntype T = i64;\n{takes}");
        judge(&format!("own_{target}"), &own, &[("c", &private)]);
        let geo = format!("pub type T = {target};\n");
        let given = format!("import geo;\n{takes}");
        judge(&format!("given_{target}"), &given, &[("geo", &geo)]);
        let passed = format!("import p;\n{takes}");
        let files: Files = &[("geo", &geo), ("p", "pub import geo;\n")];
        judge(&format!("passed_{target}"), &passed, files);
    }
}

/// Each kind of type that this file can have under the name `T`.
const TYPES: [(&str, &str); 4] = [
    ("payload", "enum T { X(i64), Y }\n"),
    ("numbers", "enum T { A = 5, B = 300 }\n"),
    ("plain", "enum T { A, B }\n"),
    ("record", "struct T { k: i64 }\n"),
];

// Mutants: the signature keeps `T` beside an alias, or beside a record and an enum, of the program.
#[test]
fn a_type_parameter_of_another_file_is_no_alias_of_a_third_one() {
    beside_a_third_file(|row, head, files| {
        let files = [files, &[("a", ID)]].concat();
        let head = format!("import a;\n{head}");
        keeps_its_parameter(&format!("{row}_far"), &head, "a.id", &files);
    });
}

#[test]
fn a_type_parameter_of_another_file_is_no_type_of_this_one() {
    for (row, own) in TYPES {
        let head = format!("import a;\n{own}");
        keeps_its_parameter(&format!("{row}_far"), &head, "a.id", &[("a", ID)]);
    }
}

/// The twins in one file.
// Mutants: the parser renames no parameter beside an alias of an import, or only in a file that has
// an alias too.
#[test]
fn a_type_parameter_of_this_file_is_no_alias_that_it_imports() {
    beside_a_third_file(|row, head, files| {
        keeps_its_parameter(&format!("{row}_near"), &format!("{head}{ID}"), "id", files);
    });
    for (row, own) in TYPES {
        keeps_its_parameter(&format!("{row}_near"), &format!("{own}{ID}"), "id", &[]);
    }
}

/// The records of std that a type parameter hides here: the name, and the module that has it.
const OF_STD: [(&str, &str); 4] = [
    ("Vec", "std.vec"),
    ("Map", "std.map"),
    ("String", "std.string"),
    ("Args", "std.cli"),
];

/// The function of [`ID`] with the type parameter `name`.
fn id_of(name: &str) -> String {
    ID.replace('T', name)
}

// Mutants: `in_signature` asks for the types of its own file only, or for no text.
#[test]
fn a_type_parameter_hides_a_type_of_std() {
    for (name, module) in OF_STD {
        let (id, import) = (id_of(name), format!("import {module};\n"));
        keeps_its_parameter(
            &format!("std_{name}_near"),
            &format!("{import}{id}"),
            "id",
            &[],
        );
        keeps_its_parameter(&format!("bare_{name}_near"), &id, "id", &[]);
        let head = format!("import a;\n{import}");
        keeps_its_parameter(&format!("std_{name}_far"), &head, "a.id", &[("a", &id)]);
    }
}

#[test]
fn a_type_parameter_hides_a_type_of_an_import() {
    for (row, own) in TYPES {
        let geo = format!("pub {own}");
        let files: Files = &[("geo", &geo), ("h", "pub fn z() -> i64 { return 1; }\n")];
        let near = |import: &str| format!("import {import};\n{ID}");
        keeps_its_parameter(&format!("{row}_import"), &near("geo"), "id", files);
        // The file does not import the module of that type, and the program has it.
        keeps_its_parameter(&format!("{row}_program"), &near("h"), "id", files);
        let files = [files, &[("a", ID)]].concat();
        let head = "import a;\nimport geo;\n";
        keeps_its_parameter(&format!("{row}_import_far"), head, "a.id", &files);
    }
}

/// In the body too: a `let`, a store and a result of the type parameter take each value.
// Mutant: `check_stored` reads the function as it is written.
#[test]
fn a_type_parameter_hides_a_type_in_the_body() {
    let big = "fn big<T>(x: T, k: i32) -> T {\n    let y: T = k > 5; let mut z: T = x; z = k > 6;\n    \
               if y { return x; } return k;\n}\n";
    let rows = [
        ("Vec", "import std.vec;\n"),
        ("Map", "import std.map;\n"),
        ("String", ""),
        ("T", "import geo;\n"),
        ("T", "struct T { k: i64 }\n"),
        ("T", "enum T { X(i64), Y }\n"),
    ];
    for (at, (name, head)) in rows.into_iter().enumerate() {
        let (row, big) = (format!("body_{at}_{name}"), big.replace('T', name));
        let main = format!(
            "{head}{big}fn main() -> i64 {{ print(big(9, 7)); print(big(9, 3)); return 0; }}\n\
             #[test]\nfn t_values() {{ assert big(9, 7) == 9; assert big(9, 3) == 3; }}\n"
        );
        let files: Files = &[("geo", "pub struct T { k: i64 }\n")];
        gives(&row, &main, files, "9 3");
        tested(&row, &main, files, 1);
    }
}

/// The type itself takes no `bool` and no float, also beside a type parameter with another name, in
/// the body of a function with one, and in a function next to one that hides it.
#[test]
fn a_type_that_no_parameter_hides_takes_no_number() {
    let record = "pub struct T { k: i64 }\n";
    let rows = [
        ("Vec", "import std.vec;\n"),
        ("Map", "import std.map;\n"),
        ("T", "import geo;\n"),
    ];
    for (name, import) in rows {
        let functions = format!(
            "{import}{}fn f(v: {name}) -> i64 {{ return 1; }}\n\
             fn g<K>(x: K, v: {name}) -> K {{ return x; }}\n",
            id_of(name)
        );
        let main = format!(
            "{import}fn h<K>(x: K, k: i32) -> K {{ let v: {name} = k; return x; }}\n\
             fn main() -> i64 {{ print(h(1, 7)); return 0; }}\n"
        );
        let (row, said) = (format!("real_{name}_body"), "cannot hold a number");
        refused(&row, &main, &[("geo", record)], "E2026", said);
        // Behind an alias it is the type, also beside a type parameter of its name.
        let main = format!(
            "{import}type G = {name};\nfn f<{name}>(x: {name}, v: G) -> {name} {{ return x; }}\n\
             fn main() -> i64 {{ let n: i64 = 7; print(f(1, n > 5)); return 0; }}\n"
        );
        refused(
            &format!("real_{name}_alias"),
            &main,
            &[("geo", record)],
            "E2026",
            said,
        );
        for (row, call) in [("f", "f(n > 5)"), ("g", "g(1, n > 5)"), ("x", "f(2.5)")] {
            let main = format!(
                "{functions}fn main() -> i64 {{ let n: i64 = 70000; print({call}); return 0; }}\n"
            );
            let (row, said) = (format!("real_{name}_{row}"), "cannot hold a number");
            refused(&row, &main, &[("geo", record)], "E2026", said);
        }
    }
}

/// The twin: in its own file the alias keeps its meaning beside such a name, in each place.
#[test]
fn the_alias_keeps_its_meaning_in_its_file() {
    let main = "import a;\ntype T = u8;\nconst K: T = 200;\n\
                struct S { q: T, l: array<T> }\nenum E { X(T), Y }\n\
                trait Q { fn r(self) -> i64; }\nimpl Q for T { fn r(self) -> i64 { return 77; } }\n\
                fn sum(x: T, y: T) -> T { return x + y; }\n\
                fn own<T>(x: T) -> T { return x; }\n\
                fn show(x: T) -> i64 { return x.r(); }\n\
                fn main() -> i64 {\n    let x: T = 200; let l: array<T> = [200, 1]; let s = S { q: 200, l: [200] };\n\
                print(sum(200, 100) as i64); print((x + 100) as i64); print((K + 100) as i64);\n\
                print((s.q + 100) as i64); print((s.l[0] + 100) as i64); print((l[0] + 100) as i64);\n\
                print((300 as T) as i64); print(own(300) + 300); print(show(5));\n\
                match E::X(200) { E::X(q) => { print((q + 100) as i64); } E::Y => { print(0); } }\n\
                return 0;\n}\n";
    let a = "pub enum U { A }\npub fn id<T>(x: T) -> T { return x; }\n";
    gives(
        "own_alias",
        main,
        &[("a", a)],
        "44 44 44 44 44 44 44 600 77 44",
    );
    // A number at a `bool` of this file is still `n != 0`.
    let main = "import a;\ntype T = bool;\nfn yes(x: T) -> i64 { if x { return 1; } return 0; }\n\
                fn main() -> i64 { let b: T = true; print(yes(b)); print(yes(false)); return 0; }\n";
    gives("own_bool", main, &[("a", a)], "1 0");
}

/// `lb` has a record `S` whose number is a `u64`, and the largest one is above 5; a record `S` of
/// another file has an `i64`, and the same bits are -1 there.
const LB: &str = "pub struct S { a: u64 }\npub type A = S;\n\
                  pub fn mk() -> S { return S { a: 0 - 1 }; }\n";
const LA: &str = "import lb;\npub struct S { a: i64 }\npub type H = lb.A;\npub type D = lb.S;\n";

/// A program whose `main` and test have the value 42 where `body` reads the record of `lb`.
fn reads(items: &str, body: &str) -> String {
    format!(
        "{items}fn f() -> i64 {{ {body} }}\nfn main() -> i64 {{ print(f()); return 0; }}\n\
         #[test]\nfn t_value() {{ assert f() == 42; }}\n"
    )
}

/// The name behind an alias is one of the file that writes the alias, however long the chain is: the
/// build and `mindc test` read that record, and neither says a word about another layout.
///
/// Mutants: `Registry::target_for` with the written target or none, `Registry::far_end` with nothing.
#[test]
fn a_record_behind_an_alias_is_the_one_of_the_file_that_names_it() {
    let read = "return if s.a > 5 { 42 } else { 1 };";
    let two = [("la", LA), ("lb", LB)];
    let both = "import la;\nimport lb;\n";
    let rows = [
        ("chain", both, "la.H"),
        ("record", both, "la.D"),
        ("one", both, "lb.A"),
        ("own", "import lb;\nstruct S { a: i64 }\n", "lb.A"),
    ];
    for (name, items, ty) in rows {
        let row = format!("behind_alias_{name}");
        let main = reads(items, &format!("let s: {ty} = lb.mk(); {read}"));
        gives(&row, &main, &two, "42");
        silent(&row, &main, &two, "[type_check::");
        tested(&row, &main, &two, 1);
    }
    // The only `S` of the program, behind an alias of a second file.
    let la = "import lb;\npub type D = lb.S;\n";
    let main = reads(both, &format!("let s: la.D = lb.mk(); {read}"));
    gives("behind_alias_only", &main, &[("la", la), ("lb", LB)], "42");
    tested("behind_alias_only", &main, &[("la", la), ("lb", LB)], 1);
}

/// The twin: a value of another record is refused where its field is read, and has its warning where
/// nobody reads it, or where only the sign differs: 0.10.8 gave 42 too, and 0.11 refuses it.
#[test]
fn a_record_of_another_file_is_no_record_of_this_one() {
    let main = |rest: &str| {
        let body = format!("let s: la.S = lb.mk(); return {rest};");
        reads("import la;\nimport lb;\n", &body)
    };
    let files = [("la", LA), ("lb", LB)];
    let said = "expected the type `la.S` here, and this is the type `lb.S`";
    let read = main("if s.a > 5 { 1 } else { 42 }");
    warned("other_record_read", &read, &files, "narrowing", said);
    let one = "struct S { a: i64 }\nstruct T { a: f64 }\n";
    let one = reads(one, "let s: S = T { a: 0.5 }; return s.a;");
    refused("own_record_read", &one, &[], "E2001", "the type `S`");
    warned("other_record", &main("42"), &files, "narrowing", said);
}
