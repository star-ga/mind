// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that std or a type parameter has too, and the places whose record nobody writes: the
//! record of a value is known, or the program is refused with the way to write it.

use crate::common::project_parity::{
    Modules, Outcome, assert_both, assert_unread_element, assert_unread_own, build_outcome,
    can_build, check, eval_passes,
};

/// The program builds and gives `want`, or for `None` it is refused with E2001 and each of `says`.
pub(super) fn row(stem: &str, main: &str, modules: Modules, want: Option<i32>, says: &[&str]) {
    match (build_outcome(stem, main, modules), want) {
        (Outcome::Score(value), Some(want)) => assert_eq!(value, want, "{stem}"),
        (Outcome::Score(value), None) => panic!("{stem}: must be refused, score {value}"),
        (Outcome::Refused(log), None) => {
            let missing = says
                .iter()
                .chain(&["E2001"])
                .find(|part| !log.contains(*part));
            assert_eq!(missing, None, "{stem}: {log}");
        }
        (Outcome::Refused(log), Some(_)) => panic!("{stem}: must build\n{log}"),
        (Outcome::Crash(log), _) => panic!("{stem}: {log}"),
    }
}

/// Release 0.10.8 built the program and read `wrong`, the value of another field: it builds, and
/// a warning names the place.
pub(super) fn warned(stem: &str, main: &str, modules: Modules, wrong: i32) {
    let (status, log) = check(&format!("{stem}_check"), main, modules);
    assert_eq!(status, 0, "{stem}: {log}");
    assert!(log.contains("refused from 0.11 on"), "{stem}: {log}");
    row(stem, main, modules, Some(wrong), &[]);
}

/// `kc` declares the record `N` with the fields in another order than the reader.
fn kc(name: &str) -> String {
    let made = format!("{name} {{ y: 20, x: 10 }}");
    format!(
        "pub struct {name} {{ y: i64, x: i64 }}\npub fn p() -> {name} {{ return {made}; }}\n\
         pub fn ls() -> array<{name}> {{ return [{made}]; }}\n\
         pub fn gx(p: {name}) -> i64 {{ return p.x; }}\n"
    )
}

const KZ: &str = "import ka;\nimport kc;\npub fn r() -> ka.R { return ka.R { n: 1, v: kc.p() }; }\n\
    pub fn e() -> ka.E { return ka.E::V(kc.ls()); }\npub fn rd(r: ka.R) -> i64 { return kc.gx(r.v); }\n";

/// `ka` writes `name` in a field and in a payload, after `head`.
fn ka(head: &str, name: &str) -> String {
    format!("{head}pub struct R {{ n: i64, v: {name} }}\npub enum E {{ V(array<{name}>), N }}\n")
}

/// Read the field and the payload of `ka` in a module with its own record `name`. A build reads no
/// element of the list in the payload, as release 0.10.8.
fn reads(
    stem: &str,
    name: &str,
    (ka_text, more): (&str, Modules),
    want: Option<i32>,
    says: &[&str],
) {
    let kc = kc(name);
    let mut modules = vec![("ka", ka_text), ("kc", kc.as_str()), ("kz", KZ)];
    modules.extend(more);
    for (place, read) in [
        ("field", "let r = kz.r(); return r.v.x;"),
        (
            "payload",
            "match kz.e() { ka.E::V(w) => { return w[0].x; } ka.E::N => {} } return 0;",
        ),
    ] {
        let main = format!(
            "import ka;\nimport kz;\nstruct {name} {{ x: i64, y: i64 }}\n\
             fn score() -> i64 {{ {read} }}\n"
        );
        let stem = format!("{stem}_{place}");
        match (place, want) {
            ("payload", Some(x)) => assert_unread_own(&stem, &main, &modules, Some(x.into())),
            _ => row(&stem, &main, &modules, want, says),
        }
    }
}

/// The name of a record of std is one of the program too.
#[test]
fn a_name_that_std_has_too_is_not_the_record_of_the_reader() {
    if !can_build() {
        return;
    }
    for name in ["Text", "Value", "File", "Box", "Args", "TermSize"] {
        let stem = format!("unseen_std_{}", name.to_lowercase());
        let says = [
            format!("`{name} (not seen in ka)`"),
            format!("`import kc;` and `kc.{name}`"),
        ];
        let says = [says[0].as_str(), says[1].as_str()];
        reads(&stem, name, (&ka("", name), &[]), None, &says);
        let seen = ka("import kc;\n", &format!("kc.{name}"));
        reads(&format!("{stem}_seen"), name, (&seen, &[]), Some(10), &[]);
    }
    // A bare `Map` is the one of the language there, and it has no field `x`.
    let (map, kc) = (ka("", "Map"), kc("Map"));
    let modules: Modules = &[("ka", &map), ("kc", &kc), ("kz", KZ)];
    let main = "import ka;\nimport kz;\nstruct Map { x: i64, y: i64 }\n\
        fn score() -> i64 { let r = kz.r(); return r.v.x; }\n";
    let outcome = build_outcome("unseen_std_map", main, modules);
    assert!(matches!(outcome, Outcome::Refused(_)));
    reads(
        "unseen_std_map_seen",
        "Map",
        (&ka("import kc;\n", "kc.Map"), &[]),
        Some(10),
        &[],
    );
}

/// A type parameter is one in its own function only, not in the module and not where it is imported.
#[test]
fn a_type_parameter_hides_a_record_in_its_own_function_only() {
    if !can_build() {
        return;
    }
    let own = "pub fn id<P>(x: P) -> P { let q: P = x; return q; }\n\
        pub fn same(n: i64) -> i64 { return id(n); }\n";
    let kt: Modules = &[("kt", "pub fn id<P>(x: P) -> P { return x; }\n")];
    let says = ["`P (not seen in ka)`", "`import kc;` and `kc.P`"];
    for (stem, head, more) in [("own", own, &[][..]), ("imported", "import kt;\n", kt)] {
        reads(
            &format!("unseen_param_{stem}"),
            "P",
            (&ka(head, "P"), more),
            None,
            &says,
        );
        for name in ["P", "kc.P"] {
            let seen = ka(&format!("import kc;\n{head}"), name);
            let stem = format!("unseen_param_{stem}_seen_{}", name.len());
            reads(&stem, "P", (&seen, more), Some(10), &[]);
        }
    }
    let numbers = "fn add<P>(x: P, y: P) -> P { let q: P = x + y; return q; }\n\
        pub fn wrapped() -> i64 { let a: u8 = 200; let b: u8 = 100; return add(a, b) as i64; }\n\
        pub fn half() -> i64 { let a: u64 = 18446744073709551615; \
        if (id(a) / 2) as i64 == 9223372036854775807 { return 1; } return 0; }\n";
    // The function itself takes what it took, also beside a record of that name in its module.
    for (stem, head) in [
        ("none", ""),
        ("import", "import kc;\n"),
        ("local", "struct P { y: i64, x: i64 }\n"),
    ] {
        let (ka, kc) = (format!("{head}{own}{numbers}"), kc("P"));
        let modules: Modules = &[("ka", &ka), ("kc", &kc)];
        let main = "import ka;\nstruct P { x: i64, y: i64 }\n\
            fn score() -> i64 { return ka.same(7) + ka.half() + ka.wrapped(); }\n";
        assert_both(&format!("param_{stem}"), main, modules, 52);
        // Only `mindc test` runs a generic function of another module.
        let main = "import ka;\nstruct P { x: i64, y: i64 }\n\
            fn score() -> i64 { let a: u8 = 200; let q = ka.id(P { x: 1, y: 2 }); \
            return (ka.id(a) + a) as i64 + q.x; }\n";
        let (passes, log) = eval_passes(&format!("param_far_{stem}"), main, modules, 145);
        assert!(passes, "{stem}: {log}");
    }
}

/// The first values of a list say which record a read takes: another one gets a warning, and one
/// that its module does not see is refused.
#[test]
fn a_list_without_a_written_type_keeps_one_record() {
    if !can_build() {
        return;
    }
    #[rustfmt::skip]
    const STORES: [(&str, &str); 7] = [
        ("push", "a.push(V); return a[1].x;"),
        ("name", "let u = V; a.push(u); return a[1].x;"),
        ("place", "a[0] = V; return a[0].x;"),
        ("set", "a.set(0, V); return a[0].x;"),
        ("way", "a.push(if n == 1 { V } else { P { x: 10, y: 4 } }); return a[1].x;"),
        ("loop", "a.push(V); let mut s = 0; for q in a { s = q.x; } return s;"),
        ("inner", "let mut b = [[P { x: 1, y: 2 }]]; b[0].push(V); return b[0][1].x;"),
    ];
    let (kc, unseen, seen) = (kc("P"), ka("", "P"), ka("import kc;\n", "kc.P"));
    for (name, store) in STORES {
        for (of, ka, value, want, says) in [
            (
                "unseen",
                &unseen,
                "r.v",
                None,
                &["`P (not seen in ka)`"][..],
            ),
            ("other", &seen, "r.v", None, &["`kc.P`"][..]),
            ("own", &seen, "P { x: 10, y: 3 }", Some(10), &[][..]),
        ] {
            let store = store.replace('V', value);
            let main = format!(
                "import ka;\nimport kz;\nstruct P {{ x: i64, y: i64 }}\nfn score() -> i64 {{ \
                 let r = kz.r(); let n = r.n; let mut a = [P {{ x: 1, y: 2 }}]; {store} }}\n"
            );
            let modules: Modules = &[("ka", ka), ("kc", &kc), ("kz", KZ)];
            let stem = format!("one_list_{name}_{of}");
            // Release 0.10.8 did not know the element of an inner list, and `mindc test` runs no
            // `push` on one.
            match (of, name) {
                ("other", "inner") => assert_unread_element(&stem, &main, modules, None),
                ("own", "inner") => assert_unread_own(&stem, &main, modules, None),
                ("other", _) => warned(&stem, &main, modules, 20),
                _ => row(&stem, &main, modules, want, says),
            }
        }
    }
}

/// A field of `lib.R { .. }` takes what the field of a record of the module takes.
#[test]
fn a_literal_of_a_record_of_another_module_keeps_its_field_types() {
    if !can_build() {
        return;
    }
    let (kc, seen) = (kc("P"), ka("import kc;\n", "kc.P"));
    for (stem, value) in [
        ("other", "P { x: 10, y: 20 }"),
        ("right", "kc.P { x: 10, y: 20 }"),
    ] {
        let main = format!(
            "import ka;\nimport kc;\nimport kz;\nstruct P {{ x: i64, y: i64 }}\n\
             fn score() -> i64 {{ return kz.rd(ka.R {{ n: 1, v: {value} }}); }}\n"
        );
        let modules: Modules = &[("ka", &seen), ("kc", &kc), ("kz", KZ)];
        match stem {
            "other" => warned("literal_other", &main, modules, 20),
            _ => row("literal_right", &main, modules, Some(10), &[]),
        }
    }
}

/// One record of the program with a name of std stays the one that is meant, unless a file imports
/// the module of std. A bare `String` or `Vec` is the one of the language.
#[test]
fn a_name_with_one_meaning_needs_no_import() {
    if !can_build() {
        return;
    }
    let (kc, unseen) = (kc("Text"), ka("", "Text"));
    let modules: Modules = &[("ka", &unseen), ("kc", &kc), ("kz", KZ)];
    let main = "import ka;\nimport kz;\nfn score() -> i64 { let r = kz.r(); return r.v.x; }\n";
    row("one_text", main, modules, Some(10), &[]);

    let main = "import ka;\nimport kz;\nstruct Box { width: i64, height: i64, row: i64, col: i64 }\n\
        fn score() -> i64 { let r = kz.r(); return r.v.width; }\n";
    let kz = "import ka;\nimport std.tui;\n\
        pub fn r() -> ka.R { return ka.R { n: 1, v: tui.tui_box_new(2, 3, 40, 10) }; }\n";
    let says = ["`Box (not seen in ka)`", "`import std.tui;` and `tui.Box`"];
    row(
        "std_value",
        main,
        &[("ka", &ka("", "Box")), ("kz", kz)],
        None,
        &says,
    );
    let seen = ka("import std.tui;\n", "Box");
    row(
        "std_value_seen",
        main,
        &[("ka", &seen), ("kz", kz)],
        Some(40),
        &[],
    );

    let main = "import ka;\nimport kc;\nstruct String { x: i64, y: i64 }\n\
        struct Vec { x: i64, y: i64 }\n\
        fn score() -> i64 { let r = ka.r(); return r.s.len() * 10 + r.v.len; }\n";
    let ka = "import std.vec;\npub struct R { s: String, v: Vec }\n\
        pub fn r() -> R { return R { s: \"abc\", v: vec_push(vec_new(), 1) }; }\n";
    let kc = "pub struct String { y: i64, x: i64 }\npub struct Vec { y: i64, x: i64 }\n";
    row(
        "language_names",
        main,
        &[("ka", ka), ("kc", kc)],
        Some(31),
        &[],
    );
}
