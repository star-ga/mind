// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A payload that starts without a type and gets a value of 8, 16 or 32 bits later has no width in 0.10:
//! `v * 1000` of a `u8` is right. `mindc test` and the built program agree, and the check warns, for release
//! 0.11 gives the payload the type of that value. More programs stand in the rows of `carried_values_run`.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test later_payload_width_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::{assert_both, eval_passes};
use common::{require_mindc, scratch_dir};
use std::process::Command;

/// `value()` of a `u8` of 200 in a sum that starts as `start`, read by `read`.
fn program(start: &str, store: &str, read: &str) -> String {
    format!(
        "fn small() -> u8 {{ return 200; }}\nfn value() -> i64 {{\n    let u: u8 = small();\n    \
         let mut o = {start};\n    {store}\n    {read}\n}}\n"
    )
}

/// 7 when `value()` is `want`: the status of a program has 8 bits.
fn judged(program: &str, want: i64) -> String {
    format!("{program}fn score() -> i64 {{ if value() == {want} {{ return 7; }} return 0; }}\n")
}

fn matched(use_of_v: &str) -> String {
    format!("return match o {{ Some(v) => {use_of_v}, None => 9, }};")
}

/// Mutant: the payload has the type of the later value (`none_arm::without_width`).
#[test]
fn both_engines_calculate_with_all_bits() {
    let cases = [
        ("none", "None", "v * 1000", 200_000),
        ("number", "Some(1)", "v * 1000", 200_000),
        ("square", "None", "v * v", 40_000),
        ("beside_u8", "None", "v * u", 40_000),
        ("difference", "None", "v - 255", -55),
        ("minus", "None", "-v", -200),
        ("each_bit", "None", "~v", -201),
        ("shift", "None", "v << 4", 3_200),
        ("mask", "None", "(v & u) * 1000", 200_000),
    ];
    for (name, start, use_of_v, want) in cases {
        let main = judged(&program(start, "o = Some(u);", &matched(use_of_v)), want);
        assert_both(&format!("later_width_{name}"), &main, &[], 7);
    }
    // A number beside the payload on another way.
    for (name, store, want) in [("way", "", -200), ("way_of_it", "o = Some(u);", 40_000)] {
        let read = "let k = match o { Some(v) => v, None => -1, }; return k * 200;";
        let main = judged(
            &program(
                "None",
                &format!("if u > 250 {{ o = Some(u); }} {store}"),
                read,
            ),
            want,
        );
        assert_both(&format!("later_width_{name}"), &main, &[], 7);
    }
    // A default with a type gives the payload none, also behind a second name.
    for (name, read) in [
        ("or", "return o.unwrap_or(u) * 200;"),
        ("or_of_a_name", "let p = o; return p.unwrap_or(u) * 200;"),
    ] {
        let main = judged(&program("None", "o = Some(u);", read), 40_000);
        assert_both(&format!("later_width_{name}"), &main, &[], 7);
    }
}

/// The built program refuses a call of a generic function with such a payload, and an element of a list that
/// is one, as in 0.10.8.
#[test]
fn a_generic_function_and_a_list_run_under_mindc_test() {
    let largest = "fn mx<T>(a: T, b: T) -> T { if a > b { return a; } return b; }\n";
    let same = "fn id<T>(x: T) -> T { return x; }\n";
    let cases = [
        ("largest", largest, "mx(v, 1000) as i64", 1000),
        ("same", same, "-id(v)", -200),
    ];
    let calls = cases.map(|(name, function, use_of_v, want)| {
        let main = program("None", "o = Some(u);", &matched(use_of_v));
        (name, function, main, want)
    });
    let list = program("None", "o = Some([u, u]);", &matched("v[1] * 1000"));
    for (name, function, main, want) in calls.into_iter().chain([("list", "", list, 200_000)]) {
        let main = judged(&format!("{function}{main}"), want);
        let stem = format!("later_width_generic_{name}");
        let (ok, log) = eval_passes(&stem, &main, &[], 7);
        assert!(ok, "{stem}: mindc test must give {want}:\n{log}");
        let (ok, _) = eval_passes(&stem, &main, &[], 0);
        assert!(!ok, "{stem}: a wrong score must fail");
    }
}

/// Mutant: a default gives a sum without a payload its type (`none_arm::default_type`).
#[test]
fn a_default_of_a_sum_without_a_payload_has_no_width() {
    for (name, start) in [("none", "None"), ("err", "Err(0)")] {
        let main = program(start, "", "return o.unwrap_or(u) * 200;");
        let stem = format!("default_width_{name}");
        assert_both(&stem, &judged(&main, 40_000), &[], 7);
        let log = check(&stem, &main);
        for part in [
            "from release 0.11 on",
            "here `u8`",
            "as `unwrap_or(u as i64)`",
            "::value_change]",
        ] {
            assert!(log.contains(part), "{name}: `{part}` is not in\n{log}");
        }
        let main = program(start, "", "return o.unwrap_or(u as i64) * 200;");
        assert_both(&format!("{stem}_cast"), &judged(&main, 40_000), &[], 7);
        let log = check(&format!("{stem}_cast"), &main);
        assert!(!log.contains("value_change"), "{name}:\n{log}");
    }
}

fn check(name: &str, main: &str) -> String {
    let dir = scratch_dir("later_payload_width").join(name);
    std::fs::create_dir_all(&dir).expect("folder");
    std::fs::write(dir.join("main.mind"), main).expect("source");
    let mut mindc = Command::new(require_mindc());
    let out = mindc
        .args(["check", "--no-fmt", "main.mind"])
        .current_dir(&dir);
    let out = out.output().expect("spawn mindc");
    let log = String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned();
    assert!(out.status.success(), "{name} is a right program:\n{log}");
    log
}

/// Mutant: a finding on such a payload keeps the code of its rule (`unheld_numbers::refusal`).
#[test]
fn each_form_whose_value_changes_says_what_to_write() {
    let cases = [
        ("number", "v * 1000", "which does not hold 1000"),
        ("square", "v * v", "a result that needs more bits is cut"),
        ("difference", "v - 5", "a difference below 0 wraps"),
        ("minus", "-v", "which holds no number below 0"),
        ("shift", "v << 4", "a result that needs more bits is cut"),
        ("bit", "v | 256", "which does not hold 256"),
        // The mask has a type of its own then: one text stands for both changes.
        ("masked_sum", "(v & u) + 1000", "which does not hold 1000"),
        ("masked_minus", "-(v & u)", "which holds no number below 0"),
    ];
    for (name, use_of_v, why) in cases {
        let main = program("None", "o = Some(u);", &matched(use_of_v));
        let log = check(name, &main);
        let line = log.lines().find(|line| line.contains(why));
        let line = line.unwrap_or_else(|| panic!("{name}: no line says `{why}`:\n{log}"));
        for part in [
            "from release 0.11 on",
            "here `u8`",
            "as `Some(u as i64)`",
            "::value_change]",
        ] {
            assert!(line.contains(part), "{name}: `{part}` is not in\n{line}");
        }
        let told = log.matches("value_change").count();
        assert_eq!(told, 1, "{name}: one text for one thing\n{log}");
        // The form that the text names has the same value in both releases, and no warning.
        let main = program("None", "o = Some(u as i64);", &matched(use_of_v));
        let log = check(&format!("{name}_cast"), &main);
        assert!(!log.contains("value_change"), "{name}:\n{log}");
    }
    for (name, use_of_v) in [("quotient", "v / 2"), ("right", "v >> 2"), ("read", "v")] {
        let main = program("None", "o = Some(u);", &matched(use_of_v));
        let log = check(name, &main);
        assert!(
            !log.contains("value_change"),
            "{name} has one value:\n{log}"
        );
    }
}
