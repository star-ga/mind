// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare name in a `match` pattern that is a constant of an imported module.
//!
//! The name binds each value. Where that hid a later arm, the program ran the wrong arm without
//! a message; it is refused now, or warned of where the arm reads the name, which a binding does
//! too. Where no arm is hidden the program keeps its value without a word.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test pattern_imported_constant_run`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

use std::process::Command;

mod common;
use common::project_parity::{Modules, assert_both, assert_refused, check, eval_passes};
use common::{gate, require_mindc, scratch_dir};

const LIMITS: (&str, &str) = (
    "limits",
    "pub const ZERO: i64 = 0;\npub const ONE: i64 = 1;\npub const base: i64 = 40;\n",
);
const MID: (&str, &str) = ("mid", "pub import limits;\n");
const BINDING: &str = "if a binding is meant, give it another name";

/// `kind(x)` is the match on line 3, its first arm at line 4, column 9; `score()` is `kind(5)`.
fn kind(import: &str, arms: &str) -> String {
    format!(
        "{import}\nfn kind(x: i64) -> i64 {{\n    match x {{\n        {arms}\n    }}\n}}\n\
         fn score() -> i64 {{\n    return kind(5);\n}}"
    )
}

/// `mindc check`, the build and `mindc test` refuse the program with E2301 at `place`.
fn assert_hidden_arm(stem: &str, main: &str, modules: Modules, place: &str) {
    let needles = ["E2301", "so an arm behind this one can never run", place];
    let (status, log) = check(stem, main, modules);
    assert_ne!(status, 0, "{stem}: check must refuse\n{log}");
    let (ok, test_log) = eval_passes(stem, main, modules, 0);
    assert!(!ok, "{stem}: mindc test must refuse\n{test_log}");
    for needle in needles {
        assert!(log.contains(needle), "{stem}: check: {needle:?}\n{log}");
        assert!(
            test_log.contains(needle),
            "{stem}: test: {needle:?}\n{test_log}"
        );
    }
    assert_refused(stem, main, modules, &needles);
}

#[test]
fn a_constant_that_hides_an_arm_is_refused() {
    let plain = "ZERO => 1,\n        _ => 9,";
    for (stem, import) in [
        ("use_whole", "use limits;"),
        ("use_item", "use limits.ZERO;"),
        ("import_whole", "import limits;"),
    ] {
        assert_hidden_arm(stem, &kind(import, plain), &[LIMITS], "main.mind:4:9");
    }
    let passed_on = kind("use mid;", plain);
    assert_hidden_arm("passed_on", &passed_on, &[LIMITS, MID], "main.mind:4:9");
    let second = kind("use limits;", "7 => 1,\n        ONE => 2,\n        _ => 9,");
    assert_hidden_arm("second_arm", &second, &[LIMITS], "main.mind:5:9");
}

/// The MLIR build writes the program and says the warning one time.
fn assert_build_warns_once(stem: &str, main: &str, modules: Modules) {
    let dir = scratch_dir("pattern_constant").join(stem);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let put = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("write");
    put(
        "Mind.toml",
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n",
    );
    put(
        "main.mind",
        &format!("{main}\nfn main() -> i64 {{\n    return score();\n}}\n"),
    );
    for (module, source) in modules {
        put(&format!("{module}.mind"), source);
    }
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", dir.join("p.bin").display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if !gate::compiled(&format!("pattern_constant::{stem}"), &out) {
        return;
    }
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        log.matches(BINDING).count(),
        1,
        "{stem}: one warning\n{log}"
    );
}

/// `mindc check` and the build accept the program with one warning at `place`; `score()` is `value`.
fn assert_check_warns(stem: &str, main: &str, modules: Modules, place: &str) {
    let (status, log) = check(stem, main, modules);
    assert_eq!(status, 0, "{stem}: check must accept\n{log}");
    for needle in [BINDING, place] {
        assert!(log.contains(needle), "{stem}: check: {needle:?}\n{log}");
    }
}

fn assert_warned(stem: &str, main: &str, modules: Modules, place: &str, value: i64) {
    assert_check_warns(stem, main, modules, place);
    assert_both(stem, main, modules, value);
    assert_build_warns_once(stem, main, modules);
}

#[test]
fn a_name_that_the_arm_reads_warns_and_keeps_the_binding() {
    let private = ("limits", "const base: i64 = 40;\n");
    let rows = [
        ("reads_zero", "ZERO => ZERO + 1,\n        _ => 9,", LIMITS),
        ("reads_base", "base => base + 1,\n        _ => 0,", LIMITS),
        (
            "reads_private",
            "base => base + 1,\n        _ => 0,",
            private,
        ),
    ];
    for (stem, arms, module) in rows {
        let main = kind("use limits;", arms);
        assert_warned(stem, &main, &[module], "main.mind:4:9", 6);
    }
}

/// A name that is not used but hides no arm: the last arm, and an arm with a guard.
#[test]
fn a_name_that_nothing_uses_warns() {
    let rows = [
        (
            "last_unread",
            "1 => 5,\n        ZERO => 9,",
            "main.mind:5:9",
            9,
        ),
        ("only_arm", "ZERO => 9,", "main.mind:4:9", 9),
        (
            "guard_unread",
            "ZERO if x > 3 => 1,\n        _ => 9,",
            "main.mind:4:9",
            1,
        ),
    ];
    for (stem, arms, place, value) in rows {
        assert_warned(stem, &kind("use limits;", arms), &[LIMITS], place, value);
    }
}

/// A name inside of a variant or a tuple is a binding, as a constant of the file is there.
#[test]
fn a_constant_in_a_part_that_hides_an_arm_warns() {
    let main = "use limits;\nfn kind(o: Option<i64>) -> i64 {\n    match o {\n        \
                Some(ZERO) => 1,\n        Some(_) => 2,\n        None => 3,\n    }\n}\n\
                fn score() -> i64 {\n    return kind(Some(5));\n}";
    assert_warned("payload", main, &[LIMITS], "main.mind:4:9", 1);
    let main = "use limits;\nfn kind(a: i64, b: i64) -> i64 {\n    match (a, b) {\n        \
                (0, y) => y,\n        (x, base) => x,\n        _ => 0,\n    }\n}\n\
                fn score() -> i64 {\n    return kind(5, 7);\n}";
    // The build has no pattern of two parts: it refuses the `match` by its name.
    assert_check_warns("part", main, &[LIMITS], "main.mind:5:9");
}

#[test]
fn a_name_that_hides_no_arm_keeps_its_value() {
    let rows: [(&str, &str, i64); 2] = [
        ("last_read", "1 => 1,\n        base => base + 1,", 6),
        (
            "guard_reads",
            "ZERO if ZERO > 3 => ZERO,\n        _ => 9,",
            5,
        ),
    ];
    for (stem, arms, value) in rows {
        let main = kind("use limits;", arms);
        let (status, log) = check(stem, &main, &[LIMITS]);
        assert!(
            status == 0 && !log.contains(BINDING),
            "{stem}: no warning\n{log}"
        );
        assert_both(stem, &main, &[LIMITS], value);
    }
}

#[test]
fn the_comparison_in_a_guard_is_right() {
    let arms = "n if n == ZERO => 1,\n        n if n == limits.ONE => 2,\n        _ => 9,";
    assert_both("guard_compares", &kind("use limits;", arms), &[LIMITS], 9);
    let main = "use limits;\nfn kind(x: i64) -> i64 {\n    match x {\n        \
                n if n == ZERO => 1,\n        _ => 9,\n    }\n}\n\
                fn score() -> i64 {\n    return kind(5) * 10 + kind(0);\n}";
    assert_both("guard_both", main, &[LIMITS], 91);
}

#[test]
fn a_payload_that_is_read_stays_a_binding() {
    let main = "use limits;\nfn kind(o: Option<i64>) -> i64 {\n    match o {\n        \
                Some(base) => base,\n        None => 0,\n    }\n}\n\
                fn score() -> i64 {\n    return kind(Some(12));\n}";
    assert_both("payload_read", main, &[LIMITS], 12);
}

#[test]
fn a_name_of_the_function_stays_a_binding() {
    let parameter = "use limits;\nfn kind(base: i64, x: i64) -> i64 {\n    match x {\n        \
                     base => base,\n        _ => 0,\n    }\n}\n\
                     fn score() -> i64 {\n    return kind(1, 5);\n}";
    assert_both("parameter", parameter, &[LIMITS], 5);
    let local = "use limits;\nfn kind(x: i64) -> i64 {\n    let base: i64 = 2;\n    \
                 let y: i64 = match x {\n        base => base + 1,\n        _ => 0,\n    };\n    \
                 return y;\n}\nfn score() -> i64 {\n    return kind(5);\n}";
    assert_both("local_let", local, &[LIMITS], 6);
}

#[test]
fn a_constant_that_no_import_gives_is_a_binding() {
    let other = ("other", "pub const spare: i64 = 3;\n");
    let near = (
        "near",
        "import other;\npub fn three() -> i64 { return spare; }\n",
    );
    let main = kind("use near;", "spare => spare,\n        _ => 0,");
    assert_both("not_given", &main, &[other, near], 5);
    let item = kind("use limits.ONE;", "base => base,\n        _ => 0,");
    assert_both("other_item", &item, &[LIMITS], 5);
}

#[test]
fn a_written_constant_is_refused_as_a_pattern() {
    let main = kind("use limits;", "limits.ZERO => 1,\n        _ => 9,");
    assert_refused("written", &main, &[LIMITS], &["compare it in a guard"]);
}
