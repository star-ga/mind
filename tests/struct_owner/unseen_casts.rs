// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The cast of a value whose type its module writes and does not see: the number of the variant of
//! an enum, on both engines, or a refusal where two types of the name give two numbers.

use crate::common::project_parity::{
    Modules, Outcome, build_outcome, can_build, check, eval_passes,
};

const CASTS: [&str; 5] = ["i64", "u64", "usize", "i32", "u8"];
pub(super) const OWN: &str = "enum P { X, Y }\n";
pub(super) const KA: &str = "pub struct R { n: i64, v: P, l: array<P> }\npub enum E { V(P), N }\n";
pub(super) const KZ: &str = "import ka;\nimport kc;\n\
    pub fn r() -> ka.R { return ka.R { n: 1, v: kc.p(), l: [kc.p()] }; }\n\
    pub fn e() -> ka.E { return ka.E::V(kc.p()); }\n";
pub(super) const PLAIN: &str = "pub enum P { Red, Green }\npub fn p() -> P { return P::Green; }\n";
pub(super) const NUMBERED: &str =
    "pub enum P { Red = 5, Green = 9 }\npub fn p() -> P { return P::Green; }\n";
pub(super) const ADDRESS: &str = "an address leaves here as a number";
const UNSEEN: &[&str] = &["E2016", "`P (not seen in ka)`", "`import kc;` and `kc.P`"];

/// A module that has `own` and reads the values of `kz`: `score()` is 1 when `body` gives `want`. An
/// exit status has 8 bits, so the program compares the whole number.
pub(super) fn main_with(own: &str, body: &str, want: i64) -> String {
    format!(
        "import ka;\nimport kz;\n{own}fn f(a: i64) -> i64 {{ return a; }}\n\
         fn value() -> i64 {{ let r = kz.r(); {body} }}\n\
         fn score() -> i64 {{ if value() == {want} {{ return 1; }} return 2; }}\n"
    )
}

/// What is wrong with the program: `score()` must be 1 in the build and under `mindc test`.
pub(super) fn wrong(stem: &str, main: &str, modules: Modules) -> Option<String> {
    let build = match build_outcome(stem, main, modules) {
        Outcome::Score(1) => None,
        Outcome::Score(_) => Some("the build gives another number".to_string()),
        Outcome::Refused(log) | Outcome::Crash(log) => {
            let line = log.lines().find(|line| line.contains("error"));
            Some(format!("no build: {}", line.unwrap_or(&log)))
        }
    };
    let (passes, _) = eval_passes(stem, main, modules, 1);
    let test = (!passes).then(|| "`mindc test` does not".to_string());
    let all: Vec<String> = build.into_iter().chain(test).collect();
    (!all.is_empty()).then(|| format!("{stem}: {}", all.join(", ")))
}

pub(super) fn none_wrong(all: Vec<String>) {
    assert!(all.is_empty(), "{} rows:\n{}", all.len(), all.join("\n"));
}

/// Each cast of the value that `read` takes as `CAST`; `of_ka` stands in the module of the type.
fn each_cast(place: &str, of_ka: &str, read: &str) {
    if !can_build() {
        return;
    }
    let mut all = Vec::new();
    for cast in CASTS {
        let ka = format!("{KA}{}", of_ka.replace("CAST", cast));
        for (of, kc, want) in [("plain", PLAIN, 1), ("numbered", NUMBERED, 9)] {
            let main = main_with(OWN, &read.replace("CAST", cast), want);
            let modules: Modules = &[("ka", &ka), ("kc", kc), ("kz", KZ)];
            all.extend(wrong(&format!("cast_{place}_{of}_{cast}"), &main, modules));
        }
    }
    none_wrong(all);
}

#[test]
fn a_cast_of_a_field_gives_the_number() {
    each_cast("field", "", "return (r.v as CAST) as i64;");
}

#[test]
fn a_cast_behind_a_let_gives_the_number() {
    each_cast(
        "let",
        "",
        "let q = r.v; let k = q as CAST; return k as i64;",
    );
}

#[test]
fn a_cast_in_a_call_gives_the_number() {
    each_cast("call", "", "return f((r.v as CAST) as i64);");
}

#[test]
fn a_cast_of_an_element_gives_the_number() {
    each_cast("list", "", "return (r.l[0] as CAST) as i64;");
}

#[test]
fn a_cast_of_a_payload_gives_the_number() {
    let read =
        "match kz.e() { ka.E::V(q) => { return (q as CAST) as i64; } ka.E::N => {} } return 77;";
    each_cast("payload", "", read);
}

#[test]
fn a_cast_in_the_module_of_the_type_gives_the_number() {
    let of_ka = "pub fn cast(r: R) -> i64 { return (r.v as CAST) as i64; }\n";
    each_cast("module", of_ka, "return ka.cast(r);");
}

/// The second type of the name is an alias or stands in a third module, or the enum has the name by
/// an alias only.
#[test]
fn the_kind_of_the_second_type_does_not_change_the_number() {
    if !can_build() {
        return;
    }
    let alias = "pub enum C { Red = 5, Green = 9 }\npub type P = C;\n\
        pub fn p() -> P { return C::Green; }\n";
    let far = |text: &str| format!("{text}\npub fn d() -> i64 {{ return 3; }}\n");
    let mut all = Vec::new();
    for (stem, own, kd, kc, want) in [
        ("own_text", "type P = string;\n", "", NUMBERED, 9),
        ("own_number", "type P = i64;\n", "", PLAIN, 1),
        ("own_alias", "enum Q { X, Y }\ntype P = Q;\n", "", PLAIN, 1),
        ("private", "", "enum P { X = 7, Y = 8 }", NUMBERED, 9),
        ("far_number", "", "pub type P = i64;", PLAIN, 1),
        ("by_alias", "", "pub type P = string;", alias, 9),
    ] {
        let kd = far(kd);
        for cast in ["i64", "u8"] {
            let main = main_with(own, &format!("return (r.v as {cast}) as i64;"), want);
            let modules: Modules = &[("ka", KA), ("kc", kc), ("kd", &kd), ("kz", KZ)];
            all.extend(wrong(&format!("cast_{stem}_{cast}"), &main, modules));
        }
    }
    none_wrong(all);
}

/// Two types of the name give two numbers for one value, or the value is of another type on one
/// path: no number is right for both, and the text says what to import.
#[test]
fn a_cast_with_two_numbers_is_refused() {
    if !can_build() {
        return;
    }
    let alias = "pub enum C { Red = 5, Green = 9 }\npub type P = C;\n\
        pub fn p() -> P { return C::Green; }\n";
    let other = "enum G { A = 3, B = 4 }\n";
    for (stem, own, kd, kc, value) in [
        ("two_enums", "", "pub enum P { X, Y }\n", alias, "r.v"),
        ("number", "", "pub type P = i64;\n", NUMBERED, "r.v"),
        (
            "path_number",
            OWN,
            "",
            NUMBERED,
            "if r.n == 2 { r.v } else { 1 }",
        ),
        (
            "path_enum",
            other,
            OWN,
            NUMBERED,
            "if r.n == 2 { r.v } else { G::B }",
        ),
    ] {
        for cast in ["i64", "u8"] {
            let main = main_with(
                own,
                &format!("let q = {value}; return (q as {cast}) as i64;"),
                9,
            );
            let modules: Modules = &[("ka", KA), ("kc", kc), ("kd", kd), ("kz", KZ)];
            let stem = format!("cast_{stem}_{cast}");
            match build_outcome(&stem, &main, modules) {
                Outcome::Refused(log) => {
                    let missing = UNSEEN.iter().find(|part| !log.contains(**part));
                    assert_eq!(missing, None, "{stem}: {log}");
                }
                Outcome::Score(value) => panic!("{stem}: must be refused, score {value}"),
                Outcome::Crash(log) => panic!("{stem}: {log}"),
            }
        }
    }
}

/// A list that a program fills with the numbers of such casts holds no places of variants: what is
/// read out of it is not compared with a variant.
#[test]
fn a_number_of_a_cast_is_no_variant_in_a_list() {
    if !can_build() {
        return;
    }
    let own = "enum P { X = 1, Y = 7 }\n";
    let kc = "pub enum P { Red = 5, Green = 7 }\npub fn p() -> P { return P::Green; }\n";
    let modules: Modules = &[("ka", KA), ("kc", kc), ("kz", KZ)];
    let program = |value: &str| {
        let read = format!(
            "let mut a = vec_new(); a = vec_push(a, P::X); a = vec_push(a, {value}); \
             if vec_get(a, 1) == P::Y {{ return r.n; }} return 0;"
        );
        format!("import std.vec;\n{}", main_with(own, &read, 1))
    };
    match build_outcome("kept_cast", &program("r.v as i64"), modules) {
        Outcome::Refused(log) => assert!(log.contains("[E2004]"), "{log}"),
        Outcome::Score(value) => panic!("must be refused, score {value}"),
        Outcome::Crash(log) => panic!("{log}"),
    }
    let twin = build_outcome("kept_variant", &program("P::Y"), modules);
    assert!(matches!(twin, Outcome::Score(1)), "the twin must build");
}

/// The address of a record leaves with a warning and has 64 bits; a number of an enum has none.
#[test]
fn only_a_record_gives_the_warning_of_an_address() {
    if !can_build() {
        return;
    }
    let record = "pub struct P { y: i64, x: i64 }\npub fn p() -> P { return P { y: 2, x: 1 }; }\n";
    for (stem, kc, address) in [("plain", PLAIN, false), ("record", record, true)] {
        let modules: Modules = &[("ka", KA), ("kc", kc), ("kz", KZ)];
        let main = main_with(OWN, "print(r.v as i64); return 0;", 0);
        let (status, log) = check(&format!("cast_warning_{stem}"), &main, modules);
        assert_eq!(status, 0, "{stem}: {log}");
        assert_eq!(log.contains(ADDRESS), address, "{stem}: {log}");
    }
    let modules: Modules = &[("ka", KA), ("kc", record), ("kz", KZ)];
    let main = main_with(OWN, "return (r.v as i32) as i64;", 0);
    match build_outcome("cast_record_i32", &main, modules) {
        Outcome::Refused(log) => assert!(log.contains("E2016"), "{log}"),
        Outcome::Score(value) => panic!("half of an address: {value}"),
        Outcome::Crash(log) => panic!("{log}"),
    }
}

/// No file can import `main`: the text says what to do where the type of `main` is the right one.
#[test]
fn the_type_of_main_moves_into_a_module() {
    if !can_build() {
        return;
    }
    let ka = "pub struct R { n: i64, v: P }\n";
    let kd = "enum P { X, Y }\npub fn d() -> i64 { return 3; }\n";
    let kc = "pub enum P { A, B }\npub fn p() -> P { return P::B; }\n";
    let score = |value: &str, right: &str| {
        format!(
            "fn score() -> i64 {{ let r = ka.R {{ n: 1, v: {value} }}; \
             if r.v == {right} {{ return 1; }} return 2; }}\n"
        )
    };
    let own = "enum P { Red, Green }\n";
    let moves = "where the `P` of `main` is the right one, move it into a module of its own that \
        `ka` and `main` import";
    let main = format!("import ka;\n{own}{}", score("P::Green", "P::Green"));
    let far = format!("import ka;\nimport kc;\n{}", score("kc.p()", "kc.P::B"));
    let line = |stem: &str, main: &str, modules: Modules| match build_outcome(stem, main, modules) {
        Outcome::Refused(log) => {
            let line = log
                .lines()
                .find(|line| line.contains("error[type-check][E2005]"));
            line.unwrap_or_else(|| panic!("{stem}: {log}")).to_string()
        }
        Outcome::Score(value) => panic!("{stem}: must be refused, score {value}"),
        Outcome::Crash(log) => panic!("{stem}: {log}"),
    };
    let text = line("way_of_main", &main, &[("ka", ka), ("kd", kd)]);
    assert!(text.contains("`import kd;` and `kd.P`"), "{text}");
    assert!(text.contains(moves), "{text}");
    // Without a type of that name in `main` the text does not speak of it.
    let text = line("way_of_far", &far, &[("ka", ka), ("kc", kc), ("kd", kd)]);
    assert!(text.contains("`import kc;` and `kc.P`"), "{text}");
    assert!(!text.contains("`main`"), "{text}");
    // What the text says builds.
    let ka = format!("import km;\n{}", ka.replace("v: P", "v: km.P"));
    let main = format!(
        "import ka;\nimport km;\n{}",
        score("km.P::Green", "km.P::Green")
    );
    let modules: Modules = &[("ka", &ka), ("kd", kd), ("km", &format!("pub {own}"))];
    none_wrong(wrong("way_done", &main, modules).into_iter().collect());
}
