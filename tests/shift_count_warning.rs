// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A constant count at or above the width of the place of its shift is taken modulo that width
//! (docs/errors.md): `mindc check` and `mindc build` warn at the count, and go on. The value of
//! the program is the one of the text, and `mindc test` says nothing.
//!
//! Mutants (src/eval/int_types):
//! - `>= i64::from(bits)` in `note_counts` is `>`: both tests are red;
//! - `note_counts` reads `self.number(right)` for each `hidden`: the first test is red;
//! - `settle_in` calls `note_counts` only for `int != Int::Wide`: the first test is red;
//! - `wide_counts` leaves `desugar_traits` out: the first test is red.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test shift_count_warning`

#![cfg(all(
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

use std::path::Path;
use std::process::Command;

mod common;

/// `@` stands before each count that gets a warning.
const ITEMS: &str = "const K: i64 = 9;
const W: u16 = 1 << K;
const HIGH: u8 = 200 >> @9;
type Byte = u8;
struct P { v: u8, w: i32 }
fn byte(v: u8) -> i64 { return v as i64; }
trait Low { fn low(self) -> u8 }
impl Low for P { fn low(self) -> u8 { return 1 << @10; } }
";

/// The body of a function with the parameter `c: i64`, and `count, width, used count` for each `@`.
type Row = (&'static str, &'static [(i64, u32, i64)]);

const ROWS: &[Row] = &[
    ("let m: u8 = (1 << @8) - 1; return m as i64;", &[(8, 8, 0)]),
    ("let m: u8 = 1 << 7; return m as i64;", &[]),
    ("let m: u8 = 200 >> @9; return m as i64;", &[(9, 8, 1)]),
    ("let m: u8 = 1 << @K; return m as i64;", &[(9, 8, 1)]),
    (
        "let m: u16 = 1 << @(K + 7); return m as i64;",
        &[(16, 16, 0)],
    ),
    ("let m: u16 = 1 << K; return m as i64;", &[]),
    ("let m: i32 = 1 << @33; return m as i64;", &[(33, 32, 1)]),
    ("let m: u32 = 1 << 31; return m as i64;", &[]),
    ("let m: u64 = 1 << @64; return m as i64;", &[(64, 64, 0)]),
    ("let m: i64 = 1 << @65; return m;", &[(65, 64, 1)]),
    ("let m: i64 = 1 << 63; return m;", &[]),
    ("let m: Byte = 3 << @8; return m as i64;", &[(8, 8, 0)]),
    (
        "let m: u8 = (1 << @8) | (1 << @12); return m as i64;",
        &[(8, 8, 0), (12, 8, 4)],
    ),
    (
        "let mut m: u8 = 0; m = 1 << @8; return m as i64;",
        &[(8, 8, 0)],
    ),
    ("return byte(1 << @8);", &[(8, 8, 0)]),
    (
        "let p = P { v: 1 << @8, w: 1 << 8 }; return byte(p.v);",
        &[(8, 8, 0)],
    ),
    ("let x: u8 = 1; return byte(x + (1 << @8));", &[(8, 8, 0)]),
    (
        "let m: u8 = if c > 1 { 1 << @8 } else { 2 }; return m as i64;",
        &[(8, 8, 0)],
    ),
    // The place gives the shift no type, or the value that moves has one, or no constant counts.
    ("let m: u8 = ((1 << 8) - 1) as u8; return m as i64;", &[]),
    ("let m = 1 << 9; return m;", &[]),
    ("let x: u8 = 3; let m: u8 = x << 8; return m as i64;", &[]),
    ("let m: u8 = 1 << c; return m as i64;", &[]),
    ("let n = 9; let m: u8 = 1 << n; return m as i64;", &[]),
    ("let m: u8 = { let K = 3; 1 << K }; return m as i64;", &[]),
];

const WORDS: &str = "the width of the place of type";

/// The program, and for each `@` in it the place and the words of its warning.
fn program() -> (String, Vec<[String; 3]>) {
    let mut marked = String::from(ITEMS);
    let mut counts = vec![(9, 8, 1), (10, 8, 2)];
    for (n, (body, row)) in ROWS.iter().enumerate() {
        marked += &format!("fn row{n}(c: i64) -> i64 {{ {body} }}\n");
        counts.extend(*row);
    }
    let mut places = Vec::new();
    for (line, text) in marked.lines().enumerate() {
        let marks = text.match_indices('@').enumerate();
        places.extend(marks.map(|(before, (at, _))| format!("{}:{}", line + 1, at + 1 - before)));
    }
    assert_eq!(
        places.len(),
        counts.len(),
        "one row of numbers for each mark"
    );
    let warning = |(place, (count, width, used)): (String, (i64, u32, i64))| {
        let count = format!("the count {count} is not below {width}, {WORDS}");
        [place, count, format!("modulo {width}, as {used}")]
    };
    let warnings = places.into_iter().zip(counts).map(warning).collect();
    (marked.replace('@', ""), warnings)
}

fn mindc(args: &[&str], file: &Path) -> (Option<i32>, String) {
    let out = Command::new(common::mindc_bin())
        .args(args)
        .arg(file)
        .output()
        .expect("run mindc");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

/// `report` holds the warnings in the order of the source, each at its place, and no other one.
fn assert_warned(route: &str, report: &str) {
    // A build writes the place on the line below the message, the check before it.
    let lines: Vec<&str> = report.lines().collect();
    let with_place = |(at, line): (usize, &&str)| match lines.get(at + 1) {
        Some(next) if next.trim_start().starts_with("--> ") => format!("{line} {next} "),
        _ => format!("{line} "),
    };
    let lines = lines.iter().enumerate();
    let found: Vec<String> = lines
        .filter(|(_, line)| line.contains(WORDS))
        .map(with_place)
        .collect();
    let (_, warnings) = program();
    assert_eq!(found.len(), warnings.len(), "{route}:\n{report}");
    for (found, [place, count, used]) in found.iter().zip(&warnings) {
        let at = format!("counts.mind:{place}");
        let placed = [" ", ":", "\u{1b}"].map(|end| found.contains(&format!("{at}{end}")));
        assert!(placed.contains(&true), "{route}: {at} is not in {found}");
        assert!(
            found.contains(count.as_str()) && found.contains(used.as_str()),
            "{route}: {at}: {count}, {used} is not in {found}"
        );
    }
}

#[test]
fn check_and_build_warn_at_each_constant_count_that_is_too_wide() {
    let dir = common::scratch_dir("shift_count_warning");
    let file = dir.join("counts.mind");
    let (text, _) = program();
    let text = text + "fn main() -> i64 { return row0(1) + row2(1); }\n";
    std::fs::write(&file, text).expect("write");
    let (code, report) = mindc(&["check", "--no-fmt"], &file);
    assert_eq!(code, Some(0), "a warning is no fault:\n{report}");
    assert_warned("check", &report);
    let exe = dir.join("counts.exe");
    let out = format!("--out={}", exe.display());
    let (code, report) = mindc(&["build", "--backend=mlir", "--no-cache", &out], &file);
    assert_eq!(code, Some(0), "{report}");
    assert_warned("build", &report);
    // `(1 << 8) - 1` is 0 and `200 >> 9` is 100: the warning changes no value.
    let status = Command::new(&exe).status().expect("run the executable");
    assert_eq!(status.code(), Some(100));
}

/// The form that the warning names has the value of a shift at 64 bits.
#[test]
fn the_form_in_the_help_gives_the_mask_without_a_warning() {
    let dir = common::scratch_dir("shift_count_mask");
    let file = dir.join("mask.mind");
    let score = "fn mask() -> i64 { let m: u8 = (1 << 8) - 1; return m as i64; }\n";
    let parity = "#[test]\nfn parity() { assert mask() == 0, \"mask\"; }\n";
    let main = "fn main() -> i64 { return mask(); }\n";
    std::fs::write(&file, [score, main, parity].concat()).expect("write");
    let (code, report) = mindc(&["check", "--no-fmt"], &file);
    assert_eq!(code, Some(0), "{report}");
    assert!(report.contains("`((1 << 8) - 1) as u8`"), "{report}");
    let (code, report) = mindc(&["test"], &file);
    assert_eq!(code, Some(0), "{report}");
    assert!(report.contains("1 passed"), "{report}");
    assert!(!report.contains(WORDS), "the tests say nothing: {report}");

    let cast = score.replace("(1 << 8) - 1", "((1 << 8) - 1) as u8");
    let parity = parity.replace("== 0", "== 255");
    std::fs::write(&file, [&cast, main, &parity].concat()).expect("write");
    let (code, report) = mindc(&["check", "--no-fmt"], &file);
    assert_eq!(code, Some(0), "{report}");
    assert!(!report.contains(WORDS), "{report}");
    let (code, report) = mindc(&["test"], &file);
    assert!(code == Some(0) && report.contains("1 passed"), "{report}");
    let exe = dir.join("mask.exe");
    let out = format!("--out={}", exe.display());
    let (code, report) = mindc(&["build", "--backend=mlir", "--no-cache", &out], &file);
    assert_eq!(code, Some(0), "{report}");
    let status = Command::new(&exe).status().expect("run the executable");
    assert_eq!(status.code(), Some(255));
}
