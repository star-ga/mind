// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Loops from a fixed seed, each two times: with the attribute and without it. The plain loop is
//! the reference. The start values, the factors and the bounds stand at the ends of their types,
//! the ranges are empty, reversed and short, and the sums pass the type.
//!
//! Faults that turn a row red: a condition of `hold` in `src/opt/collapse/proof.rs` that always
//! holds (`marked_and_plain_agree`), a sum in the closed form that is not that of the receipt
//! (`a_receipt_of_far_bounds_verifies`), a start at a 32-bit parameter that is not made 64 bits
//! wide (`a_loop_counts_from_a_parameter_of_32_bits`).

use super::{TARGET, legs, mindc_bin, prints, ran, scratch_dir};
use std::process::Command;

/// Numbers from a fixed seed (xorshift).
struct Seed(u64);

impl Seed {
    fn next(&mut self, below: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % below
    }

    fn pick<'a>(&mut self, from: &[&'a str]) -> &'a str {
        from[self.next(from.len())]
    }
}

/// A type, the numbers at its ends and in its middle, and ranges at its ends.
struct Kind {
    ty: &'static str,
    numbers: &'static [&'static str],
    /// The type of the bounds and the ranges.
    bounds: &'static str,
    ranges: &'static [(&'static str, &'static str)],
}

const SIGNED: &[(&str, &str)] = &[
    ("0", "9"),
    ("1", "8"),
    ("5", "5"),
    ("9", "2"),
    ("0 - 7", "4"),
    ("9223372036854775790", "9223372036854775807"),
    ("9223372036854775807", "0 - 9223372036854775807 - 1"),
    ("0 - 9223372036854775807 - 1", "0 - 9223372036854775799"),
];

const KINDS: &[Kind] = &[
    Kind {
        ty: "i64",
        numbers: &[
            "0",
            "1",
            "0 - 1",
            "7",
            "1099511627776",
            "9223372036854775807",
            "0 - 9223372036854775807 - 1",
        ],
        bounds: "i64",
        ranges: SIGNED,
    },
    Kind {
        ty: "u64",
        numbers: &["0", "1", "7", "9223372036854775808", "18446744073709551615"],
        bounds: "u64",
        ranges: &[
            ("0", "9"),
            ("3", "3"),
            ("9", "2"),
            ("9223372036854775800", "9223372036854775815"),
            ("18446744073709551600", "18446744073709551615"),
            ("18446744073709551615", "0"),
        ],
    },
    Kind {
        ty: "usize",
        numbers: &["0", "1", "7", "4294967296"],
        bounds: "usize",
        ranges: &[
            ("0", "9"),
            ("3", "3"),
            ("9", "2"),
            ("4294967290", "4294967301"),
        ],
    },
    Kind {
        ty: "i32",
        numbers: &["0", "1", "7", "2147483647", "0 - 2147483648"],
        bounds: "i64",
        ranges: SIGNED,
    },
    Kind {
        ty: "u32",
        numbers: &["0", "1", "7", "2147483648", "4294967295"],
        bounds: "i64",
        ranges: SIGNED,
    },
    Kind {
        ty: "i16",
        numbers: &["0", "1", "7", "32767", "0 - 32768"],
        bounds: "i64",
        ranges: SIGNED,
    },
    Kind {
        ty: "u8",
        numbers: &["0", "1", "7", "128", "255"],
        bounds: "i64",
        ranges: SIGNED,
    },
];

/// The bodies of a loop over the accumulator `s`, the names `a` and `b` and the variable `i`.
const SUMS: &[&str] = &[
    "a * i + b",
    "i * a + b",
    "b + i",
    "a * (i + b)",
    "0 - i * a",
    "i - b",
];
const COUNTS: &[&str] = &["a", "a + b", "1", "a * b"];
const FACTORS: &[&str] = &["a", "a + b", "a - b", "3", "0 - a"];
/// Each one has one end after 7 rounds from 7 and from 12.
const MAPS: &[&str] = &["half(s)", "s / 3 + 1", "if_big(s)", "s % 5"];

const CASES: usize = 24;

fn program() -> (String, Vec<String>) {
    let mut seed = Seed(0x9E37_79B9_7F4A_7C15);
    let mut src = "fn half(x: i64) -> i64 { x / 2 }
fn if_big(x: i64) -> i64 { let y: i64 = 1; if x < 100 { let y: i64 = 50; if y > 60 { return 3; } } y }
"
    .to_string();
    let (mut calls, mut rows) = (Vec::new(), Vec::new());
    let shown = |from: &str| !from.contains(' ') && !from.starts_with("18");
    for kind in KINDS {
        let (ty, bounds) = (kind.ty, kind.bounds);
        for case in 0..CASES {
            let wide = ty == bounds;
            let is_map = case % 4 == 3 && ty == "i64";
            let step = match (case % 4, wide) {
                (0 | 1, true) => format!("s + ({})", seed.pick(SUMS)),
                (0 | 1, false) => format!("s + ({})", seed.pick(COUNTS)),
                (3, true) if ty == "i64" => seed.pick(MAPS).to_string(),
                _ => format!("s * ({})", seed.pick(FACTORS)),
            };
            // A map has a closed form for constant bounds.
            let ranges = kind
                .ranges
                .iter()
                .filter(|(lo, hi)| !is_map || shown(lo) && shown(hi));
            let ranges: Vec<_> = ranges.collect();
            let (lo, hi) = *ranges[seed.next(ranges.len())];
            let (from, to) = match seed.next(3) {
                _ if is_map => (lo, hi),
                0 if shown(lo) && shown(hi) => (lo, hi),
                1 if !lo.contains(' ') && lo.len() < 19 => (lo, "hi"),
                _ => ("lo", "hi"),
            };
            let start = seed.pick(kind.numbers);
            let runs = |lo: &str, hi: &str| lo.parse::<i64>().ok() < hi.parse::<i64>().ok();
            let start = match seed.next(2) {
                1 if is_map && runs(lo, hi) => {
                    "let mut s: i64 = 7; if a < b { s = 12; }".to_string()
                }
                _ if is_map => "let mut s: i64 = 7;".to_string(),
                0 if !start.contains(' ') => format!("let mut s: {ty} = {start};"),
                _ => format!("let mut s: {ty} = 1; if lo < hi {{ s = b; }}"),
            };
            for (which, mark) in [("plain", ""), ("marked", "#[collapse] ")] {
                src += &format!(
                    "fn {which}_{ty}_{case}(a: {ty}, b: {ty}, lo: {bounds}, hi: {bounds}) -> {ty} {{ {start} {mark}for i in {from}..{to} {{ s = {step} }} s }}\n"
                );
            }
            for _ in 0..3 {
                let (a, b) = (seed.pick(kind.numbers), seed.pick(kind.numbers));
                let at = format!("({a}, {b}, {lo}, {hi})");
                calls.push(format!(
                    "print(plain_{ty}_{case}{at} as i64); print(marked_{ty}_{case}{at} as i64);\n"
                ));
                rows.push(format!(
                    "{ty} {case}: {start} {from}..{to} s = {step} at {at}"
                ));
            }
        }
    }
    for (part, calls) in calls.chunks(40).enumerate() {
        src += &format!("fn part{part}() -> i64 {{\n{}0\n}}\n", calls.concat());
    }
    let parts = 0..calls.len().div_ceil(40);
    let parts: String = parts.map(|part| format!("part{part}(); ")).collect();
    src += &format!("pub fn main() -> i64 {{ {parts}0 }}\n");
    (src, rows)
}

#[test]
fn marked_and_plain_agree() {
    let (src, rows) = program();
    let Some((text, status)) = ran("random", &src) else {
        return;
    };
    let values: Vec<&str> = text.split(' ').collect();
    assert_eq!((values.len(), status), (2 * rows.len(), 0));
    assert_eq!(rows.len(), 504, "3 calls of 24 loops of 7 types");
    let differ: Vec<String> = rows
        .iter()
        .zip(values.chunks(2))
        .filter(|(_, pair)| pair[0] != pair[1])
        .map(|(row, pair)| format!("{row}: plain {}, marked {}", pair[0], pair[1]))
        .collect();
    assert!(differ.is_empty(), "{}", differ.join("\n"));
    let zero = values.iter().filter(|value| **value == "0").count();
    assert!(zero * 3 < values.len(), "{zero} of the values are 0");
}

/// A stop of the plain loop is a stop of the marked one.
#[test]
fn a_stop_stays() {
    let front = "fn over(x: i64) -> i64 { 10 / x }
fn at(x: i64) -> i64 { let xs: [i64; 3] = [1, 2, 3]; let k: i64 = x + 1; xs[k] }
fn zero(n: i64) -> i64 { n - n }
";
    let rows = [
        ("ratio", "for i in 0..n { s = s * (7 / zero) }"),
        ("rest", "for i in 0..n { s = s * (7 % zero) }"),
        ("term", "for i in 0..n { s = s + 7 / zero }"),
        ("bound", "for i in 0..(n / zero) { s = s + i }"),
        ("start", "for i in (n / zero)..n { s = s * 3 }"),
        ("map", "for i in 0..9 { s = over(s - s) }"),
        ("index", "for i in 0..9 { s = at(s) }"),
    ];
    for (stem, body) in rows {
        for turns in [0, 4] {
            let map = matches!(stem, "map" | "index");
            let of = |mark: &str| {
                format!(
                    "{front}fn f(n: i64) -> i64 {{ let zero: i64 = zero(n); let mut s: i64 = 1; {mark}{body} s }}\npub fn main() -> i64 {{ print(f({turns})); 0 }}\n"
                )
            };
            let Some(plain) = ran(&format!("stop_{stem}_plain"), &of("")) else {
                return;
            };
            let stops = map || matches!(stem, "bound" | "start") || turns > 0;
            assert_eq!(plain.1 != 0, stops, "{stem} {turns}: {plain:?}");
            let marked = of("#[collapse] ");
            let (status, text) = legs::check(TARGET, &format!("stop_{stem}"), &marked);
            // A map that stops has no closed form. A sum with a term that stops is refused for
            // its bounds, as 0.10.6 refuses it.
            if map || stem == "term" {
                let code = if map { "E2214" } else { "E2215" };
                assert!(status == 1 && text.contains(code), "{stem}: {text}");
                continue;
            }
            assert_eq!(status, 0, "{stem}: {text}");
            let marked = ran(&format!("stop_{stem}_marked"), &marked);
            assert_eq!(marked, Some(plain), "{stem} {turns}");
        }
    }
}

/// Constant bounds whose sum is near the end of the type: the receipt is derived again.
#[test]
fn a_receipt_of_far_bounds_verifies() {
    let src = "pub fn main() -> i64 {
    let mut s: i64 = 0; #[collapse] for i in 4611686018427387900..4611686018427387904 { s = s + (3 * i + 7) }
    let mut t: i64 = 0; #[collapse] for i in 0..100 { t = t + (3 * i + 7) }
    s + t
}
";
    let dir = scratch_dir(TARGET);
    let (path, out) = (dir.join("receipt.mind"), dir.join("receipt.mic3"));
    std::fs::write(&path, src).expect("write the program");
    let run = |args: &[&std::ffi::OsStr]| {
        let out = Command::new(mindc_bin()).args(args).output();
        let out = out.expect("spawn mindc");
        let text = [out.stdout, out.stderr].concat();
        (
            out.status.code(),
            String::from_utf8_lossy(&text).into_owned(),
        )
    };
    let (status, text) = run(&[path.as_ref(), "--emit-evidence".as_ref(), out.as_ref()]);
    assert_eq!(status, Some(0), "{text}");
    let (status, text) = run(&["verify".as_ref(), out.as_ref()]);
    assert_eq!(status, Some(0), "{text}");
    assert!(text.contains("2 loop-collapse receipt"), "{text}");
}

/// A loop counts in 64 bits: a parameter of 32 bits is its start, with the sign of its type.
#[test]
fn a_loop_counts_from_a_parameter_of_32_bits() {
    for (ty, lo, hi, want) in [
        ("u32", "4294967290", "4294967295", "21474836460 26 243 24"),
        ("i32", "0 - 5", "4", "-9 26 19683 24"),
    ] {
        for (kind, mark) in [("plain", ""), ("marked", "#[collapse] ")] {
            let src = format!(
                "fn sum(lo: {ty}, hi: {ty}) -> i64 {{ let mut s: i64 = 0; {mark}for i in lo..hi {{ s = s + i }} s }}
fn power(lo: {ty}, hi: {ty}) -> i64 {{ let mut s: i64 = 1; {mark}for i in lo..hi {{ s = s * 3 }} s }}
fn named(lo: {ty}, hi: {ty}) -> i64 {{ let from = lo; let mut s: i64 = 0; {mark}for i in (from + 1)..hi {{ s = s + (i + 1) }} s }}
pub fn main() -> i64 {{ print(sum({lo}, {hi})); print(sum(5, 9)); print(power({lo}, {hi})); print(named(5, 9)); 0 }}
"
            );
            prints(&format!("half_{ty}_{kind}"), &src, want);
        }
    }
}

/// A loop carries 64 bits: a variable starts it from a parameter or a call of 32 bits, with the
/// sign of its type, and wraps at 32 bits.
#[test]
fn a_loop_carries_a_start_of_32_bits() {
    for (ty, big, want) in [
        ("u32", "4294967290", "21 21 32 32 32"),
        ("i32", "2147483642", "-2147483627 -2147483627 32 32 32"),
    ] {
        for (kind, mark) in [("plain", ""), ("marked", "#[collapse] ")] {
            let src = format!(
                "fn one(x: {ty}) -> {ty} {{ x }}
fn named(a0: {ty}, n: i64) -> {ty} {{ let mut a: {ty} = a0; {mark}for i in 0..n {{ a = a + 3 }} a }}
fn open(a0: {ty}, n: i64) -> {ty} {{ let mut a = a0; {mark}for i in 0..n {{ a = a + 3 }} a }}
fn set(a0: {ty}, n: i64) -> {ty} {{ let mut a: {ty} = 1; a = a0; {mark}for i in 0..n {{ a = a + 3 }} a }}
fn call(a0: {ty}, n: i64) -> {ty} {{ let mut a: {ty} = one(a0); if n > 0 {{ {mark}for i in 0..n {{ a = a + 3 }} }} a }}
pub fn main() -> i64 {{ print(named({big}, 9) as i64); print(open({big}, 9) as i64); print(named(5, 9) as i64); print(set(5, 9) as i64); print(call(5, 9) as i64); 0 }}
"
            );
            prints(&format!("carry_{ty}_{kind}"), &src, want);
        }
    }
}
