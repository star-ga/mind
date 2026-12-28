// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A calculation with a value whose type its module writes and does not see: an enum has no operator,
//! so it is refused unless the value can be a record, and the number of a cast calculates.

use super::unseen_casts::{ADDRESS, KA, KZ, NUMBERED, OWN, PLAIN, main_with, none_wrong, wrong};
use crate::common::project_parity::{Modules, Outcome, build_outcome, can_build, check};

const ALIAS: &str = "pub enum C { Red = 5, Green = 9 }\npub type P = C;\n\
    pub fn p() -> P { return C::Green; }\n";
const TEXT: &str = "type P = string;\n";

/// The types of the name: the one of the reader, the module of the value, and its number.
const WORLDS: [(&str, &str, &str, i64); 5] = [
    ("two_enums", OWN, NUMBERED, 9),
    ("one_enum", TEXT, NUMBERED, 9),
    ("beside_number", "type P = i64;\n", NUMBERED, 9),
    ("alias", TEXT, ALIAS, 9),
    ("beside_sum", "enum P { A(i64), B }\n", PLAIN, 1),
];

/// Each program with `V` as the value is refused with one of `codes` and the import to write.
fn all_refused(place: &str, codes: &[&str], programs: &[(&str, &str)]) {
    if !can_build() {
        return;
    }
    let mut all = Vec::new();
    for (world, own, kc, _) in WORLDS {
        for (name, body) in programs {
            let main = main_with(own, &body.replace('V', "r.v"), 0);
            let modules: Modules = &[("ka", KA), ("kc", kc), ("kz", KZ)];
            let stem = format!("{place}_{world}_{name}");
            match build_outcome(&stem, &main, modules) {
                Outcome::Refused(log)
                    if codes.iter().any(|code| log.contains(code))
                        && log.contains("`P (not seen in ka)`")
                        && log.contains("`import kc;` and `kc.P`")
                        && !log.contains(ADDRESS) => {}
                Outcome::Refused(log) => all.push(format!("{stem}: another text\n{log}")),
                Outcome::Score(_) => all.push(format!("{stem}: builds")),
                Outcome::Crash(log) => all.push(format!("{stem}: {log}")),
            }
        }
    }
    none_wrong(all);
}

#[test]
fn a_sum_with_an_unseen_enum_is_refused() {
    let programs = [
        ("add", "return V + 1;"),
        ("add_right", "return 1 + V;"),
        ("sub", "return V - 1;"),
        ("sub_right", "return 20 - V;"),
        ("add_name", "let k = V + r.n; return k;"),
        ("add_store", "let mut s = 1; s += V; return s;"),
        ("element", "return r.l[0] + 1;"),
        ("print", "print(V + 1); return 0;"),
    ];
    all_refused("sum", &["[E2005]"], &programs);
}

#[test]
fn a_product_with_an_unseen_enum_is_refused() {
    let programs = [
        ("mul", "return V * 2;"),
        ("div", "return V / 1;"),
        ("rem", "return V % 4;"),
        ("shl", "return V << 1;"),
        ("shr", "return V >> 1;"),
        ("neg", "return -V;"),
    ];
    all_refused("product", &["[E2005]"], &programs);
}

#[test]
fn an_unseen_enum_is_not_compared_with_a_number() {
    let programs = [
        ("eq", "if V == 9 { return 1; } return 0;"),
        ("ne", "if V != 9 { return 1; } return 0;"),
    ];
    all_refused("number", &["[E2004]", "[E2005]"], &programs);
}

/// A name with a written number type is no way around it: its tag is not the number.
#[test]
fn a_place_of_a_number_takes_no_unseen_enum() {
    let programs = [
        ("let", "let k: i64 = V; return k + 1;"),
        ("result", "return V;"),
        ("argument", "return f(V);"),
    ];
    all_refused("place", &["[E2001]"], &programs);
}

/// Where the tag of each variant is its number, a place of 64 bits takes the value as before; and
/// beside a number, where each value is one, so does a sum.
#[test]
fn a_value_that_runs_as_its_number_is_taken() {
    if !can_build() {
        return;
    }
    let (number, far) = (
        "type P = i64;\n",
        "pub type P = i64;\npub fn p() -> P { return 9; }\n",
    );
    let place = "let k: i64 = r.v; return k + f(r.v);";
    for (stem, own, kc, body, want) in [
        ("place_number", number, PLAIN, place, 2),
        ("place_text", TEXT, PLAIN, place, 2),
        (
            "equal_number",
            TEXT,
            PLAIN,
            "if r.v == 1 { return 1; } return 0;",
            1,
        ),
        ("sum_enum", number, PLAIN, "return r.v + 1;", 2),
        ("sum_number", OWN, far, "return r.v + 1;", 10),
        ("sum_no_enum", TEXT, far, "return r.v + 1;", 10),
    ] {
        let main = main_with(own, body, want);
        let modules: Modules = &[("ka", KA), ("kc", kc), ("kz", KZ)];
        let score = build_outcome(&format!("placed_{stem}"), &main, modules);
        assert!(matches!(score, Outcome::Score(1)), "{stem}: must build");
    }
}

/// Beside a record a written number is no value of the name, but 0, which asks for no record.
#[test]
fn beside_a_record_an_unseen_enum_is_compared_with_0_alone() {
    if !can_build() {
        return;
    }
    let own = "struct P { x: i64, y: i64 }\n";
    let mut all = Vec::new();
    for (of, kc) in [("plain", PLAIN), ("numbered", NUMBERED)] {
        let modules: Modules = &[("ka", KA), ("kc", kc), ("kz", KZ)];
        for (name, asks) in [
            ("eq", "r.v == 9"),
            ("left", "9 == r.v"),
            ("ne", "r.v != 9"),
            ("tag", "r.v == 1"),
            ("element", "r.l[0] == 9"),
        ] {
            let body = format!("if {asks} {{ return 1; }} return 0;");
            match build_outcome(
                &format!("record_{of}_{name}"),
                &main_with(own, &body, 0),
                modules,
            ) {
                Outcome::Refused(log) if log.contains("[E2004]") => {}
                Outcome::Refused(log) => all.push(format!("{of}_{name}: another code\n{log}")),
                Outcome::Score(_) => all.push(format!("{of}_{name}: builds")),
                Outcome::Crash(log) => all.push(format!("{of}_{name}: {log}")),
            }
        }
        for (name, asks) in [("null", "r.v != 0"), ("null_left", "0 != r.v")] {
            let main = main_with(own, &format!("if {asks} {{ return 1; }} return 0;"), 1);
            all.extend(wrong(&format!("record_{of}_{name}"), &main, modules));
        }
    }
    none_wrong(all);
}

/// Beside a text, which is never stored there, the value is compared with a variant.
#[test]
fn an_unseen_plain_enum_is_compared_with_its_variant() {
    if !can_build() {
        return;
    }
    let body = "if r.v == kc.P::Green { return 1; } return 0;";
    let main = format!("import kc;\n{}", main_with("", body, 1));
    let kd = "pub type P = string;\npub fn d() -> i64 { return 3; }\n";
    let modules: Modules = &[("ka", KA), ("kc", PLAIN), ("kd", kd), ("kz", KZ)];
    let (status, log) = check("equal_variant", &main, modules);
    assert_eq!(status, 0, "{log}");
    let mut all = Vec::new();
    for (name, body) in [
        ("equal", body),
        ("left", "if kc.P::Green == r.v { return 1; } return 0;"),
        ("other", "if r.v != kc.P::Red { return 1; } return 0;"),
        (
            "element",
            "if r.l[0] == kc.P::Green { return 1; } return 0;",
        ),
        ("result", "if r.v == kc.p() { return 1; } return 0;"),
        (
            "name",
            "let g = kc.P::Green; if r.v == g { return 1; } return 0;",
        ),
        ("match", "return match r.v { kc.P::Green => 1, _ => 0 };"),
    ] {
        let main = format!("import kc;\n{}", main_with("", body, 1));
        all.extend(wrong(&format!("variant_{name}"), &main, modules));
    }
    none_wrong(all);
}

/// The twin: what comes out of a cast is a number for each operator.
#[test]
fn the_number_of_a_cast_calculates() {
    if !can_build() {
        return;
    }
    let mut all = Vec::new();
    // Beside a number an enum with written numbers has no cast: `a_cast_with_two_numbers_is_refused`.
    let worlds = WORLDS.iter().filter(|world| world.0 != "beside_number");
    for &(world, own, kc, n) in worlds {
        let modules: Modules = &[("ka", KA), ("kc", kc), ("kz", KZ)];
        for (name, body, want) in [
            ("add", "return V + 1;", n + 1),
            ("sub", "return V - 1;", n - 1),
            ("sub_right", "return 20 - V;", 20 - n),
            ("mul", "return V * 2;", n * 2),
            (
                "rest",
                "return V / 1 * 1000 + V % 4 * 100 + (V << 1) + (V >> 1);",
                n * 1000 + n % 4 * 100 + (n << 1) + (n >> 1),
            ),
            ("neg", "return -V;", -n),
            ("store", "let mut s = 1; s += V; return s;", n + 1),
        ] {
            let main = main_with(own, &body.replace('V', "(r.v as i64)"), want);
            all.extend(wrong(&format!("cast_{world}_{name}"), &main, modules));
        }
    }
    none_wrong(all);
}

/// The address of a record calculates as before, also where the value can only perhaps be one.
#[test]
fn an_unseen_record_keeps_its_address() {
    if !can_build() {
        return;
    }
    let record = "pub struct P { y: i64, x: i64 }\npub fn p() -> P { return P { y: 2, x: 1 }; }\n";
    let own = "struct P { x: i64, y: i64 }\n";
    let body = "let q = r.v + 8; if q - 8 == r.v { return 1; } return 0;";
    for (stem, own) in [("two", own), ("beside_enum", OWN)] {
        let main = main_with(own, body, 1);
        let modules: Modules = &[("ka", KA), ("kc", record), ("kz", KZ)];
        match build_outcome(&format!("address_{stem}"), &main, modules) {
            Outcome::Score(1) => {}
            Outcome::Score(value) => panic!("{stem}: {value}"),
            Outcome::Refused(log) | Outcome::Crash(log) => panic!("{stem}: {log}"),
        }
    }
}
