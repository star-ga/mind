// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An assignment on an inner way (a branch, an arm, a loop body) can leave a shorter array in a
//! name of a longer type. A later use of the name at a place that declares the longer length is
//! E2001 only when every way leaves it shorter; one way alone is a warning.

#![cfg(all(unix, feature = "mlir-build", feature = "std-surface"))]

mod common;

use common::project_parity::{assert_refused, check, eval_passes};

/// The program with `body` as the statements of `score`.
fn program(body: &str) -> String {
    format!(
        "fn tri() -> [i64; 3] {{ let b: [i64; 3] = [1, 2, 3]; return b; }}\n\
         fn two() -> [i64; 2] {{ let b: [i64; 2] = [4, 5]; return b; }}\n\
         fn third(a: [i64; 3]) -> i64 {{ return a[2]; }}\n\
         fn first(a: [i64; 3]) -> i64 {{ return a[0]; }}\n\
         fn sum(a: [i64; 3], n: i64) -> i64 {{ let mut s = 0; for k in 0..n {{ s = s + a[k]; }} return s; }}\n\
         fn score() -> i64 {{ let mut a = tri(); let mut i = 0; let mut n = 0; {body} }}\n"
    )
}

/// `line:column` of the name in the first `third(a)` behind `mark`.
fn place(main: &str, mark: &str) -> String {
    let from = main.find(mark).expect("the mark");
    let at = from + main[from..].find("third(a)").expect("a use") + "third(".len();
    let line = main[..at].matches('\n').count() + 1;
    let column = at - main[..at].rfind('\n').map_or(0, |end| end + 1) + 1;
    format!("{line}:{column}")
}

/// `mindc check` says E2001 at the use behind `mark`, and the build writes no image.
fn refused(stem: &str, body: &str, mark: &str) {
    let main = program(body);
    let (status, log) = check(stem, &main, &[]);
    let line = format!(
        "main.mind:{}: error: type mismatch: expected `[i64; 3]`, found `[i64; 2]` \
         [type_check::E2001]",
        place(&main, mark)
    );
    assert_eq!(status, 1, "{stem}: check must refuse\n{log}");
    assert!(log.contains(&line), "{stem}: {line:?} is absent\n{log}");
    assert_refused(stem, &main, &[], &["E2001"]);
}

/// `mindc check` refuses nothing, and `mindc test` gives `score`.
fn accepted(stem: &str, body: &str, score: i64) {
    let main = program(body);
    let (status, log) = check(stem, &main, &[]);
    assert_eq!(status, 0, "{stem}: check must accept\n{log}");
    let (passes, log) = eval_passes(stem, &main, &[], score);
    assert!(passes, "{stem}: mindc test must give {score}:\n{log}");
}

#[test]
fn a_shorter_array_from_every_way_is_refused() {
    let body = "a = two(); return third(a);";
    refused("way_straight", body, "return third");
    let body = "if a[0] > 0 { a = two(); } else { a = two(); } return third(a);";
    refused("way_each", body, "return third");
    let body = "match a[0] { 1 => { a = two(); } _ => a = two() } return third(a);";
    refused("way_each_arm", body, "return third");
}

/// What one way alone leaves is a warning at its assignment.
#[test]
fn a_shorter_array_from_one_way_is_a_warning() {
    for (stem, body) in [
        ("way_if", "if a[0] > 0 { a = two(); } return third(a);"),
        (
            "way_else",
            "if a[0] > 0 { n = 1; } else { a = two(); } return third(a) + n;",
        ),
        (
            "way_arm",
            "match a[0] { 1 => { a = two(); } _ => { a = tri(); } } return third(a);",
        ),
        (
            "way_while",
            "while i < 1 { a = two(); i = i + 1; } return third(a);",
        ),
        (
            "way_for",
            "for k in 0..1 { a = two(); n = k; } return third(a) + n;",
        ),
        (
            "way_before",
            "while i < 2 { n = n + third(a); a = two(); i = i + 1; } return n;",
        ),
        (
            "way_after_return",
            "if n > 0 { return 0; } a = two(); return third(a);",
        ),
        (
            "way_outer_name",
            "if a[0] > 0 { a = two(); let a = tri(); n = third(a); } return third(a) + n;",
        ),
    ] {
        warned(stem, &program(body));
    }
}

/// Right programs: the shorter value is never read past its end.
#[test]
fn a_right_program_with_one_short_way_runs() {
    for (stem, body, score) in [
        (
            "way_count",
            "n = 3; if a[0] > 0 { a = two(); n = 2; } return sum(a, n);",
            9,
        ),
        (
            "way_first",
            "if a[0] > 0 { a = two(); } return first(a);",
            4,
        ),
        (
            "way_guarded",
            "let b: [i64; 3] = two(); if b[0] > 100 { return third(b); } return b[0];",
            4,
        ),
        (
            "way_bare_arm",
            "match a[0] { 1 => a = two(), _ => {} } return a[0];",
            4,
        ),
    ] {
        let main = program(body);
        warned(stem, &main);
        let (passes, log) = eval_passes(stem, &main, &[], score);
        assert!(passes, "{stem}: mindc test must give {score}:\n{log}");
    }
}

#[test]
fn a_name_of_an_inner_list_is_another_one() {
    let body = "if a[0] > 0 { let a = two(); n = a[1]; } return third(a) + n;";
    accepted("way_inner_name", body, 8);
}

#[test]
fn an_assignment_of_the_full_length_ends_it() {
    let body = "if a[0] > 0 { a = two(); } a = tri(); return third(a);";
    accepted("way_full_again", body, 3);
    let body = "if a[0] > 0 { a = two(); a = tri(); } return third(a);";
    accepted("way_full_inside", body, 3);
}

/// A written index at or past the shorter length, and a use on a later way of its own, are
/// warnings: they refuse nothing.
#[test]
fn what_can_not_be_seen_is_a_warning() {
    for (stem, body) in [
        ("way_index", "if a[0] > 0 { a = two(); } return a[2];"),
        (
            "way_later",
            "if a[0] > 0 { a = two(); } if a[0] > 9 { n = third(a); } return n;",
        ),
    ] {
        let (status, log) = check(stem, &program(body), &[]);
        assert_eq!(status, 0, "{stem}: a warning refuses nothing\n{log}");
        assert!(log.contains("type_check::value_change"), "{stem}\n{log}");
    }
}

/// A way out in front of the full length, or a `let` of an inner list, does not end the name:
/// the shorter value is said at its assignment.
#[test]
fn the_full_length_behind_a_way_out_is_said() {
    for (stem, body) in [
        (
            "way_break",
            "while i < 3 { a = two(); if i == 1 { break; } a = tri(); i = i + 1; } return third(a);",
        ),
        (
            "way_continue",
            "while i < 3 { a = two(); i = i + 1; if i == 1 { continue; } a = tri(); } return third(a);",
        ),
        (
            "way_inner_let",
            "if a[0] > 0 { a = two(); let a = tri(); n = a[1]; } return a[2] + n;",
        ),
    ] {
        warned(stem, &program(body));
    }
}

/// `mindc check` refuses nothing and names the value.
fn warned(stem: &str, main: &str) {
    let (status, log) = check(stem, main, &[]);
    assert_eq!(status, 0, "{stem}: a warning refuses nothing\n{log}");
    assert!(log.contains("type_check::value_change"), "{stem}\n{log}");
}

/// A use behind an assignment on one way, and a use of an inner name of the same spelling, are
/// not uses of the value: the check refuses none of these right programs.
#[test]
fn an_index_behind_another_binding_is_not_sure() {
    for (stem, body) in [
        (
            "way_then_full",
            "let mut b: [i64; 3] = two(); if a[0] > 0 { b = tri(); } return b[2];",
        ),
        (
            "way_full_each",
            "let mut b: [i64; 3] = two(); if n > 0 { b = tri(); } else { b = tri(); } return b[2];",
        ),
    ] {
        warned(stem, &program(body));
    }
    for (stem, body, score) in [
        (
            "way_block_name",
            "let b: [i64; 3] = two(); let m = { let b = tri(); b[2] }; return m + b[1];",
            8,
        ),
        (
            "way_arm_name",
            "let b: [i64; 3] = two(); match a[2] { b => { n = b; } } return n + b[1];",
            8,
        ),
    ] {
        accepted(stem, body, score);
    }
}
