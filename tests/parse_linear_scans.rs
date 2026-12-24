// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Parse time for char literals grows linearly: they are timed against a control of the
//! same size that has no such scan. What enums cost is printed, without a limit: beside
//! structs, and for four times the size of the same shape. Since 25 December 2026 no test
//! asks that enum names and enum variants grow in a line: the times are too short to be
//! judged beside other tests. Four times the size took 4.1 to 5.4 times the time alone and
//! up to 9.2 times with other tests beside it.
//!
//! Gate: `cargo test --test parse_linear_scans`

use std::io::Write;
use std::time::{Duration, Instant};

const MAX_RATIO: f64 = 3.0;

fn best_parse_time(src: &str) -> Duration {
    (0..3)
        .map(|_| {
            let t = Instant::now();
            libmind::parser::parse(src).unwrap_or_else(|e| panic!("parse failed: {e:?}"));
            t.elapsed()
        })
        .min()
        .expect("three runs")
}

fn assert_near_control(label: &str, shape: &str, control: &str) {
    let ts = best_parse_time(shape).as_secs_f64();
    let tc = best_parse_time(control).as_secs_f64().max(1e-4);
    assert!(
        ts / tc < MAX_RATIO,
        "{label}: {ts:.4} s vs control {tc:.4} s (ratio {:.1}, limit {MAX_RATIO})",
        ts / tc
    );
}

/// The padding makes each char literal pay for any scan to the end of the file.
fn padded_fn(lits: impl Fn(usize) -> String, n: usize) -> String {
    let mut s = String::from("fn main() -> i64 {\n    let mut t = 0\n");
    for i in 0..n {
        s.push_str(&format!("    t = {}\n", lits(i)));
    }
    s.push_str("    return t\n}\n");
    s.push_str(&" ".repeat(2_000_000));
    s.push('\n');
    s
}

#[test]
fn char_literals_scale_like_int_literals() {
    let n = 2_000;
    let shape = padded_fn(|_| "'a'".to_string(), n);
    let control = padded_fn(|_| "97".to_string(), n);
    assert_near_control("char literal", &shape, &control);
}

/// `set<0` can begin a collection call or compare a name: many of them cost one read of the text.
#[test]
fn a_comparison_of_a_collection_name_scales_like_one_of_another_name() {
    for shape in ["set<0", "map<0", "array<0"] {
        let other = shape.replacen(['s', 'm', 'a'], "x", 1);
        let shape = padded_fn(|_| shape.to_string(), 2_000);
        let control = padded_fn(|_| other.clone(), 2_000);
        assert_near_control("collection name", &shape, &control);
    }
}

fn enum_names(n: usize) -> String {
    (0..n).map(|i| format!("enum E{i} {{ A }}\n")).collect()
}

fn enum_variants(n: usize) -> String {
    let names: Vec<String> = (0..n).map(|i| format!("V{i}")).collect();
    format!("enum E {{ {} }}\n", names.join(", "))
}

fn structs(n: usize) -> String {
    (0..n)
        .map(|i| format!("struct E{i} {{ a: i64 }}\n"))
        .collect()
}

#[test]
fn the_time_of_enums_is_printed() {
    let ratio = |label: &str, shape: &str, control: &str| {
        let (ts, tc) = (best_parse_time(shape), best_parse_time(control));
        let ratio = ts.as_secs_f64() / tc.as_secs_f64().max(1e-4);
        format!("{label}: {ts:.1?} to {tc:.1?}, ratio {ratio:.1}, no limit\n")
    };
    let lines = [
        ratio(
            "12000 enums to 12000 structs",
            &enum_names(12_000),
            &structs(12_000),
        ),
        ratio(
            "24000 enums to 6000",
            &enum_names(24_000),
            &enum_names(6_000),
        ),
        ratio(
            "24000 variants to 6000",
            &enum_variants(24_000),
            &enum_variants(6_000),
        ),
    ];
    // Not `eprintln!`: the test runner keeps that back when the test passes.
    std::io::stderr()
        .write_all(lines.concat().as_bytes())
        .expect("write to stderr");
}
