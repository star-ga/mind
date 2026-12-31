// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare type name with several meanings in the program, where one of them is an alias or an enum,
//! or comes through a `pub import`: each module reads its own meaning, or the read is refused.

use super::unseen_names::{row, warned};
use crate::common::project_parity::{
    Modules, Outcome, assert_unread_element, assert_unread_own, build_outcome, can_build,
};

const OWN: &str = "struct P { x: i64, y: i64 }\nfn gx(p: P) -> i64 { return p.x; }\n";

/// Each way in which `kc` gives a type `P` with the fields in another order than the reader's own.
const ALIASES: [(&str, &str, &str); 4] = [
    (
        "own",
        "pub struct Q { y: i64, x: i64 }\npub type P = Q;\n",
        "Q",
    ),
    (
        "chain",
        "pub struct Q { y: i64, x: i64 }\npub type B = Q;\npub type P = B;\n",
        "Q",
    ),
    ("far", "import kd;\npub type P = kd.Q;\n", "kd.Q"),
    ("far_bare", "import kd;\npub type P = Q;\n", "Q"),
];

const KD: &str = "pub struct Q { y: i64, x: i64 }\n";
const KZ: &str = "import ka;\nimport kc;\npub fn r() -> ka.R { return ka.R { n: 1, v: kc.p() }; }\n\
    pub fn e() -> ka.E { return ka.E::V(kc.ls()); }\n";
const UNSEEN: &[&str] = &["`P (not seen in ka)`", "`import kc;` and `kc.P`"];

fn kc(head: &str, literal: &str) -> String {
    let made = format!("{literal} {{ y: 20, x: 10 }}");
    format!(
        "{head}pub fn p() -> P {{ return {made}; }}\npub fn ls() -> array<P> {{ return [{made}]; }}\n"
    )
}

fn ka(head: &str, name: &str) -> String {
    format!("{head}pub struct R {{ n: i64, v: {name} }}\npub enum E {{ V(array<{name}>), N }}\n")
}

/// A field or a payload of `ka` names an alias of `kc`.
#[test]
fn an_alias_that_a_module_does_not_see_is_not_the_record_of_the_reader() {
    if !can_build() {
        return;
    }
    let reads = [
        ("field", "let r = kz.r(); return r.v.x;", Some(10)),
        ("argument", "let r = kz.r(); return gx(r.v);", None),
        (
            "pattern",
            "let r = kz.r(); let P { x, y } = r.v; return x;",
            None,
        ),
        (
            "push",
            "let r = kz.r(); let mut a: array<P> = []; a.push(r.v); return a[0].x;",
            None,
        ),
        (
            "payload",
            "match kz.e() { ka.E::V(w) => { return w[0].x; } ka.E::N => {} } return 0;",
            Some(10),
        ),
    ];
    for (of, head, literal) in ALIASES {
        let kc = kc(head, literal);
        for (seen, ka) in [
            ("unseen", ka("", "P")),
            ("bare", ka("import kc;\n", "P")),
            ("module", ka("import kc;\n", "kc.P")),
        ] {
            for (place, read, right) in reads {
                let main = format!("import ka;\nimport kz;\n{OWN}fn score() -> i64 {{ {read} }}\n");
                let modules: Modules = &[("ka", &ka), ("kc", &kc), ("kd", KD), ("kz", KZ)];
                let stem = format!("alias_{of}_{seen}_{place}");
                match (seen, place) {
                    ("unseen", _) => {}
                    (_, "argument") => {
                        warned(&stem, &main, modules, 20);
                        continue;
                    }
                    (_, "push") => {
                        assert_unread_element(&stem, &main, modules, Some(10));
                        continue;
                    }
                    (_, "payload") => {
                        assert_unread_own(&stem, &main, modules, Some(10));
                        continue;
                    }
                    _ => {}
                }
                let (want, says) = match seen {
                    "unseen" => (None, UNSEEN),
                    _ => (right, &[][..]),
                };
                row(&stem, &main, modules, want, says);
            }
        }
    }
}

/// The result of a function names the alias, and the reader has a record of that name.
#[test]
fn a_result_type_is_the_record_behind_the_alias() {
    if !can_build() {
        return;
    }
    for (of, head, literal) in ALIASES {
        let kc = kc(head, literal);
        for (name, ret, body, read) in [
            ("bare", "P", "kc.p()", "r.x"),
            ("module", "kc.P", "kc.p()", "r.x"),
            ("list", "array<kc.P>", "kc.ls()", "r[0].x"),
        ] {
            let kz = format!("import kc;\npub fn q() -> {ret} {{ return {body}; }}\n");
            let main = format!(
                "import kz;\n{OWN}fn score() -> i64 {{ let r = kz.q(); return {read}; }}\n"
            );
            let modules: Modules = &[("kc", &kc), ("kd", KD), ("kz", &kz)];
            let stem = format!("alias_result_{of}_{name}");
            match name {
                "list" => assert_unread_own(&stem, &main, modules, Some(10)),
                _ => row(&stem, &main, modules, Some(10), &[]),
            }
        }
    }
}

/// `P` of `kc` is a number, a text or an enum.
#[test]
fn a_type_that_is_no_record_is_not_the_record_of_the_reader() {
    if !can_build() {
        return;
    }
    for (of, given) in [
        (
            "number",
            "pub type P = i64;\npub fn p() -> P { return 10; }\n",
        ),
        (
            "text",
            "pub type P = string;\npub fn p() -> P { return \"ab\"; }\n",
        ),
        (
            "enum",
            "pub enum P { A(i64), B }\npub fn p() -> P { return P::A(5); }\n",
        ),
    ] {
        let main = format!(
            "import ka;\nimport kz;\n{OWN}fn score() -> i64 {{ let r = kz.r(); return r.v.x; }}\n"
        );
        let kz =
            "import ka;\nimport kc;\npub fn r() -> ka.R { return ka.R { n: 1, v: kc.p() }; }\n";
        let modules: Modules = &[
            ("ka", "pub struct R { n: i64, v: P }\n"),
            ("kc", given),
            ("kz", kz),
        ];
        row(&format!("no_record_{of}"), &main, modules, None, UNSEEN);
    }
}

/// `pub import` gives the types of a module on, a plain `import` does not.
#[test]
fn a_record_that_an_import_passes_on_is_seen() {
    if !can_build() {
        return;
    }
    let record = kc("pub struct P { y: i64, x: i64 }\n", "P");
    let alias = kc("pub struct Q { y: i64, x: i64 }\npub type P = Q;\n", "Q");
    let other = "pub struct P { x: i64, y: i64 }\n";
    let plain = "import kc;\npub fn one() -> i64 { return 1; }\n";
    let passes: [(&str, Modules, bool); 6] = [
        ("module", &[("km", "pub import kc;\n")], true),
        ("item", &[("km", "pub use kc.P;\n")], true),
        (
            "two_steps",
            &[("km", "pub import kn;\n"), ("kn", "pub import kc;\n")],
            true,
        ),
        // A ring of modules has an end.
        (
            "ring",
            &[
                ("km", "pub import kn;\npub import kc;\n"),
                ("kn", "pub import km;\n"),
            ],
            true,
        ),
        ("plain", &[("km", plain)], false),
        (
            "two_records",
            &[("km", "pub import kc;\npub import kn;\n"), ("kn", other)],
            false,
        ),
    ];
    let places = [
        (
            "local",
            "pub fn mk() -> i64 { let q: P = P { y: 20, x: 10 }; return q.x; }\n",
            "return ka.mk();",
        ),
        (
            "result",
            "pub fn mk() -> P { return P { y: 20, x: 10 }; }\n",
            "let r = ka.mk(); return r.x;",
        ),
        (
            "field",
            "pub struct R { v: P }\npub fn mk() -> R { return R { v: P { y: 20, x: 10 } }; }\n",
            "let r = ka.mk(); return r.v.x;",
        ),
    ];
    for (of, kc) in [("record", &record), ("alias", &alias)] {
        for (pass, more, seen) in passes {
            for (place, text, read) in places {
                let ka = format!("import km;\n{text}");
                let main = format!("import ka;\n{OWN}fn score() -> i64 {{ {read} }}\n");
                let mut modules = vec![("ka", ka.as_str()), ("kc", kc.as_str())];
                modules.extend(more);
                let want = seen.then_some(10);
                let stem = format!("passed_{of}_{pass}_{place}");
                row(&stem, &main, &modules, want, &[]);
            }
        }
    }
}

/// An alias of a record with the name of the record is no second meaning.
#[test]
fn an_alias_with_the_name_of_its_record_is_that_record() {
    if !can_build() {
        return;
    }
    let kc = kc("pub struct P { y: i64, x: i64 }\n", "P");
    let km = "import kc;\npub type P = kc.P;\n";
    let read = "fn score() -> i64 { let r = kz.r(); return r.v.x; }\n";
    let unseen = ka("", "P");
    let modules: Modules = &[("ka", &unseen), ("kc", &kc), ("km", km), ("kz", KZ)];
    let main = format!("import ka;\nimport kz;\n{read}");
    row("one_record", &main, modules, Some(10), &[]);
    let seen = ka("import km;\n", "P");
    let modules: Modules = &[("ka", &seen), ("kc", &kc), ("km", km), ("kz", KZ)];
    let main = format!("import ka;\nimport kz;\n{OWN}{read}");
    row("one_record_beside", &main, modules, Some(10), &[]);
}

/// A name that holds such a value on one path only is no record of the reader either.
#[test]
fn a_value_that_is_unseen_on_one_path_is_unseen() {
    if !can_build() {
        return;
    }
    let kc = kc("pub struct P { y: i64, x: i64 }\n", "P");
    let ka = ka("", "P");
    for (stem, body) in [
        (
            "way",
            "let u = if r.n == 1 { V } else { P { x: 10, y: 2 } }; return gx(u);",
        ),
        (
            "arm",
            "let u = match r.n { 1 => V, _ => P { x: 10, y: 2 } }; return gx(u);",
        ),
        (
            "store",
            "let mut u = P { x: 10, y: 2 }; if r.n == 1 { u = V; } return gx(u);",
        ),
        (
            "list",
            "let mut u = [P { x: 10, y: 2 }]; if r.n == 1 { u = [V]; } return gx(u[0]);",
        ),
    ] {
        for (of, value, want) in [
            ("unseen", "r.v", None),
            ("own", "P { x: 10, y: 3 }", Some(10)),
        ] {
            let body = body.replace('V', value);
            let main = format!(
                "import ka;\nimport kz;\n{OWN}fn score() -> i64 {{ let r = kz.r(); {body} }}\n"
            );
            let modules: Modules = &[("ka", &ka), ("kc", &kc), ("kz", KZ)];
            let says = if want.is_none() { UNSEEN } else { &[] };
            row(&format!("one_path_{stem}_{of}"), &main, modules, want, says);
        }
    }
}

/// Two modules have a type `P` and none of the two is a record: an unseen one is not the reader's.
#[test]
fn an_unseen_enum_or_text_is_not_the_type_of_the_reader() {
    if !can_build() {
        return;
    }
    let kz = "import ka;\nimport kc;\npub fn r() -> ka.R { return ka.R { n: 1, v: kc.p() }; }\n";
    let text = "pub type P = string;\npub fn p() -> P { return \"ab\"; }\n";
    let number = "pub type P = i64;\npub fn p() -> P { return 1; }\n";
    let sum = "pub enum P { A(i64), B }\npub fn p() -> P { return P::A(5); }\n";
    let plain = "pub enum P { Red, Green }\npub fn p() -> P { return P::Green; }\n";
    let of_match = "match r.v { P::A(q) => { return q; } P::B => { return 0; } } return 1;";
    let equal = "if r.v == P::Green { return 1; } return 0;";
    for (stem, own, given, read, code) in [
        (
            "text",
            "type P = i64;",
            text,
            "print(r.v); return 0;",
            "E2001",
        ),
        (
            "number",
            "type P = string;",
            number,
            "print(r.v); return 0;",
            "E2001",
        ),
        ("sum", "enum P { B, A(i64) }", sum, of_match, "E2001"),
        ("plain", "enum P { Green, Red }", plain, equal, "E2005"),
    ] {
        let main = format!(
            "import ka;\nimport kz;\n{own}\nfn score() -> i64 {{ let r = kz.r(); {read} }}\n"
        );
        for seen in [false, true] {
            let ka = if seen {
                "import kc;\npub struct R { n: i64, v: kc.P }\npub fn n(r: R) -> i64 { return r.n; }\n"
            } else {
                "pub struct R { n: i64, v: P }\npub fn n(r: R) -> i64 { return r.n; }\n"
            };
            let modules: Modules = &[("ka", ka), ("kc", given), ("kz", kz)];
            let stem = format!("no_record_{stem}_{seen}");
            if seen {
                // The twin: the module sees the type, and the value goes through.
                let main = format!(
                    "import ka;\nimport kz;\n{own}\nfn score() -> i64 {{ return ka.n(kz.r()); }}\n"
                );
                row(&stem, &main, modules, Some(1), &[]);
                continue;
            }
            match build_outcome(&stem, &main, modules) {
                Outcome::Refused(log) => {
                    let error = format!("error[type-check][{code}]");
                    let line = log.lines().find(|line| line.starts_with(&error));
                    let line = line.unwrap_or_else(|| panic!("{stem}: {log}"));
                    let missing = UNSEEN.iter().find(|part| !line.contains(**part));
                    assert_eq!(missing, None, "{stem}: {log}");
                }
                Outcome::Score(value) => panic!("{stem}: must be refused, score {value}"),
                Outcome::Crash(log) => panic!("{stem}: {log}"),
            }
        }
    }
}

/// The alias of a module stands before a record of that name in its import.
#[test]
fn an_alias_of_the_module_stands_before_an_imported_record() {
    if !can_build() {
        return;
    }
    let kc = kc("pub struct P { y: i64, x: i64 }\n", "P");
    let main = format!(
        "import ka;\n{OWN}fn score() -> i64 {{ let r = ka.mk(); let l = ka.lw(); return r.x * 10 + l[0].x; }}\n"
    );
    let ka = "import kc;\npub struct W { x: i64, a: i64, y: i64 }\npub type P = W;\n\
        pub fn mk() -> P { return W { a: 1, x: 10, y: 3 }; }\n\
        pub fn lw() -> array<P> { return [W { a: 1, x: 5, y: 3 }]; }\n";
    assert_unread_own("own_alias", &main, &[("ka", ka), ("kc", &kc)], Some(105));
    let main = "import ka;\nfn score() -> i64 { return ka.one(7) + 1; }\n";
    let ka = "import kc;\npub type P = i64;\npub fn one(a: P) -> P { return a; }\n";
    row("own_number", main, &[("ka", ka), ("kc", &kc)], Some(8), &[]);
}

/// Where each type of the name is a number, a value of it is read as an `i64`, with a warning.
#[test]
fn an_unseen_name_of_numbers_only_stays_a_number() {
    if !can_build() {
        return;
    }
    let main = "import ka;\nimport kz;\ntype P = u8;\n\
        fn score() -> i64 { let r = kz.r(); let y: P = 5; return r.v / 2 + y as i64; }\n";
    let kc = "pub type P = i64;\npub fn p() -> P { return 10; }\n";
    let kz = "import ka;\nimport kc;\npub fn r() -> ka.R { return ka.R { n: 1, v: kc.p() }; }\n";
    let ka = "pub struct R { n: i64, v: P }\n";
    let modules: Modules = &[("ka", ka), ("kc", kc), ("kz", kz)];
    row("numbers_only", main, modules, Some(10), &[]);
}
