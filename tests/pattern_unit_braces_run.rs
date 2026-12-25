// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `E::V { }` in a pattern is the variant `E::V` that holds no value, in each arm order.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test pattern_unit_braces_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
use common::project_parity::assert_both;
use common::{legs, require_mindc, scratch_dir};

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Mutant: the braced pattern of a unit variant matches nothing, or ends the chain of `if`.
#[test]
fn braces_behind_a_unit_variant_match_it() {
    let src = "enum Shape { Circle(i64), Empty }
fn of(s: Shape) -> i64 {
    return match s { Shape::Empty { } => 3, Shape::Circle(r) => r, }
}
fn last(s: Shape) -> i64 {
    return match s { Shape::Circle(r) => r, Shape::Empty { } => 4, }
}
fn score() -> i64 {
    let first = of(Shape::Empty) == 3 && of(Shape::Circle(5)) == 5
    if first && last(Shape::Empty) == 4 && last(Shape::Circle(2)) == 2 { return 42 }
    return 0
}";
    assert_both("pattern_unit_braces", src, &[], 42);
}

/// Mutant: a variant with braces is looked up by its written name only, so in a program whose
/// import has an enum of the same name the pattern does not build and the value has no parts.
#[test]
fn braces_behind_a_variant_of_the_own_enum_beside_an_imported_one() {
    let main = "import kit;

enum E { B, A }
enum F { B { y: i64 }, A { x: i64 } }
fn unit(f: E) -> i64 {
    return match f { E::A { } => 2, E.B { } => 1, };
}
fn named(f: F) -> i64 {
    return match f { F::A { x } => x, F::B { y } => y + 1, };
}
fn or_two(o: Option<i64>) -> i64 {
    return match o { Some(v) => v, None { } => 2, };
}
fn first(o: Option<i64>) -> i64 {
    return match o { None { } if true => 3, Some(v) => v, None { } => 4, };
}
fn options() -> i64 {
    return or_two(None) * 1000 + or_two(Some(5)) * 100 + first(None) * 10 + first(Some(6));
}
fn score() -> i64 {
    let value: E = E::A { };
    let a: F = F::A { x: 5 };
    let b: F = F.B { y: 6 };
    let units = unit(E::B) * 100 + unit(value) * 10 + kit.inside();
    return units * 100 + named(a) * 10 + named(b);
}
fn main() -> i64 {
    return (score() == 12157 && options() == 2536) as i64 * 42;
}

#[test]
fn t() {
    assert score() == 12157
    assert options() == 2536
}
";
    let kit = "pub enum E { A, B }
pub enum F { A { x: i64 }, B { y: i64 } }

enum K { B, A }

pub fn inside() -> i64 {
    let f: K = K::B { };
    return match f { K::A { } => 2, K::B { } => 1, };
}
";
    let other = "pub enum K { A, B }\n";
    let dir = project(
        "own_beside_imported",
        main,
        &[("kit", kit), ("other", other)],
    );
    for args in [&["check", "--no-fmt", "--no-lint"][..], &["test"][..]] {
        let out = mindc(&dir, args);
        assert!(out.status.success(), "{args:?}: {}", text(&out));
    }
    let build = [
        "build",
        "--backend",
        "mlir",
        "--emit=binary",
        "--no-cache",
        "--out=p.bin",
    ];
    let out = mindc(&dir, &build);
    assert!(out.status.success(), "build: {}", text(&out));
    let ran = Command::new(dir.join("p.bin")).output().expect("run");
    assert_eq!(ran.status.code(), Some(42), "{}", text(&ran));
}

fn project(stem: &str, main: &str, modules: &[(&str, &str)]) -> PathBuf {
    let dir = scratch_dir("pattern_unit_braces").join(stem);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    std::fs::create_dir_all(dir.join("src")).expect("folder");
    let manifest = "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n\
        [build]\nentry = \"src/main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("manifest");
    let main = ("main", main);
    for (name, source) in modules.iter().chain([&main]) {
        let path = dir.join(format!("src/{name}.mind"));
        std::fs::write(path, source).expect("source");
    }
    dir
}

fn mindc(dir: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(require_mindc());
    command.args(args).current_dir(dir);
    command.output().expect("spawn mindc")
}

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr)
    )
}

/// Mutant: `-x` of a payload that is still the bits of its slot does not build.
#[test]
fn a_payload_of_an_option_is_negated() {
    let src = "enum E { V(f64), N }
fn of(o: Option<f64>) -> i64 {
    return match o { Some(x) => { let y = -x; 1 }, None => 5, }
}
fn own(e: E) -> i64 {
    return match e { E::V(x) => { let y = -x; if y < 0.0 { 1 } else { 2 } }, E::N => 5, }
}
fn score() -> i64 {
    let none: Option<f64> = None
    return of(none) * 10 + own(E::V(1.5))
}";
    assert_both("pattern_payload_negated", src, &[], 51);
}

/// Mutant: the native route lowers a struct pattern as fields of an unknown variant, so its
/// refusal has no key of the lane.
#[test]
fn the_native_lane_refuses_a_struct_pattern_by_a_key() {
    let src = "struct P { x: i64, y: i64 }
fn main() -> i64 {
    let p: P = P { x: 3, y: 4 }
    let P { x, y } = p
    return x + y
}";
    let ran = legs::native("pattern_native_record", "record_let", src);
    assert!(
        matches!(&ran, legs::Native::Refused(key) if key == "lane.source.struct"),
        "{ran:?}"
    );
}
