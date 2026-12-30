// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A comparison of a `u64` or `usize` and a signed integer answers for the two numbers: a signed
//! side below 0 is the smaller one and equals none. `u == -1 as u64` compares the words and finds that
//! mark. `u == -1` and a pattern `-1` are refused: `tests/number_below_zero.rs`. `u < 0` is false, `u >= 0` is true, and both have a warning.
//! The answers are the same in a build and in `mindc test`; the native back end gives them or
//! refuses the program by name.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// Each line with the mark `// = N` prints N. `T` stands for the unsigned type. `x` is 7, `t` has
/// all 64 bits set and `m` is -1.
const TABLE: &str = r#"import std.vec;
import std.map;

const LOW: i64 = -1;

struct Row {
    wide: T,
    low: i64,
}

fn b(c: bool) -> i64 {
    if c { 1 } else { 0 }
}

fn seven() -> T {
    7
}

fn minus() -> i64 {
    0 - 1
}

fn of_params(x: T, m: i64) -> i64 {
    b(x > m)
}

fn main() -> i64 {
    let x: T = 7;
    let m: i64 = -1;
    let p: i64 = 9;
    let t: T = 18446744073709551615;
    let w: Vec<T> = vec_push(vec_new(), 7);
    let signed: Vec<i64> = vec_push(vec_new(), minus());
    let mut held: map<i64, T> = map_new();
    held = map_insert(held, 1, 7);
    let r: Row = Row { wide: 7, low: minus() };
    let e = vec_get(w, 0);
    print(b(x > -1)); // = 1
    print(b(x >= -1)); // = 1
    print(b(x < -1)); // = 0
    print(b(x <= -1)); // = 0
    print(b(-1 < x)); // = 1
    print(b(-1 >= x)); // = 0
    print(b(t > -1)); // = 1
    print(b(x > m)); // = 1
    print(b(x >= m)); // = 1
    print(b(x != m)); // = 1
    print(b(x == m)); // = 0
    print(b(x < m)); // = 0
    print(b(x <= m)); // = 0
    print(b(m < x)); // = 1
    print(b(m <= x)); // = 1
    print(b(m > x)); // = 0
    print(b(m >= x)); // = 0
    print(b(m == x)); // = 0
    print(b(m != x)); // = 1
    print(b(x < p)); // = 1
    print(b(x == p)); // = 0
    print(b(p > x)); // = 1
    print(b(t > m)); // = 1
    print(b(t > p)); // = 1
    print(b(t == m)); // = 0
    print(b(m < t)); // = 1
    print(b(x >= 0)); // = 1
    print(b(0 <= x)); // = 1
    print(b(x > 0)); // = 1
    print(b(x == 0)); // = 0
    print(b(x > LOW)); // = 1
    print(b(vec_get(w, 0) > -1)); // = 1
    print(b(vec_get(w, 0) > m)); // = 1
    print(b(e > -1)); // = 1
    print(b(map_get(held, 1) > m)); // = 1
    print(b(seven() > m)); // = 1
    print(b(x > minus())); // = 1
    print(b(r.wide > r.low)); // = 1
    print(b(x > r.low)); // = 1
    print(b(x > vec_get(signed, 0))); // = 1
    print(b(x - 8 > m)); // = 1
    print(b(x > -m)); // = 1
    print(b(x > m - 1)); // = 1
    print(b(t > x)); // = 1
    print(b(m < p)); // = 1
    print(of_params(x, m)); // = 1
    print(b(x > m && m < x)); // = 1
    print(b(x < m || x == m)); // = 0
    print(match x { n if n > m => 1, _ => 0 }); // = 1
    print(if x > m { 1 } else { 0 }); // = 1
    let mut turns: i64 = 0;
    while x > m && turns < 3 {
        turns = turns + 1;
    }
    print(turns); // = 3
    let mut down: i64 = 2;
    while m < x && down > m {
        down = down - 1;
    }
    print(down); // = -1
    return 0;
}
"#;

/// Narrow signed sides are numbers too, and each side of a comparison runs one time, the left
/// one first.
const SIDES: &str = r#"fn b(c: bool) -> i64 {
    if c { 1 } else { 0 }
}

fn said(mark: i64, value: i64) -> i64 {
    print(mark);
    value
}

fn wide(mark: i64, value: u64) -> u64 {
    print(mark);
    value
}

fn of_i32(x: u64, s: i32) -> i64 {
    b(x > s)
}

fn of_i16(x: u64, s: i16) -> i64 {
    b(s < x)
}

fn of_i8(x: u64, s: i8) -> i64 {
    b(x == s)
}

fn of_u32(x: u32, s: i64) -> i64 {
    b(x > s)
}

fn main() -> i64 {
    let big: u64 = 18446744073709551615;
    let c: i32 = -1;
    let d: i16 = -1;
    let e: i8 = -1;
    print(of_i32(7, -1)); // = 1
    print(of_i16(7, -1)); // = 1
    print(of_i8(big, -1)); // = 0
    print(of_u32(4294967295, -1)); // = 1
    let x: u64 = 7;
    print(b(x > c)); // = 1
    print(b(d < x)); // = 1
    print(b(big == e)); // = 0
    print(b(big > (c + 0))); // = 1
    let first = wide(10, 7) > said(20, -1);
    print(b(first)); // = 1
    let second = said(30, -1) > wide(40, 7);
    print(b(second)); // = 0
    let third = wide(50, 7) > -1;
    print(b(third)); // = 1
    let fourth = said(55, -1) == wide(60, 7);
    print(b(fourth)); // = 0
    let nested = wide(70, 1) > said(80, b(wide(90, 0) > said(100, -1)));
    print(b(nested)); // = 0
    return 0;
}
"#;

/// What `SIDES` prints: the marks of its calls stand between its values.
const SIDES_OUT: &str = "1 1 0 1 1 1 0 1 10 20 1 30 40 0 50 1 55 60 0 70 90 100 80 0";

/// Constants, patterns and ranges: each line is a mutant's catch. A comparison reads the number of a
/// constant.
const PLACES: &str = r#"const LOW = -1;
const AGAIN = LOW;
const TOP = 18446744073709551615;
fn b(c: bool) -> i64 { if c { 1 } else { 0 } }
fn pick(t: u64) -> i64 { match t { 1 => 1, 18446744073709551615 => 2, _ => 3 } }
fn turns(a: i64, x: u64) -> i64 { let mut n: i64 = 0; for i in a..x { n = n * 10 + i + 2; } n }
fn count(x: u64, e: i64) -> i64 { let mut n: i64 = 0; for _i in x..e { n = n + 1; } n }
fn of_u64(p: &u64, q: &u64) -> i64 { let mut n: i64 = 0; for _i in p..q { n = n + 1; } n }
fn of_i64(p: &i64, q: &i64) -> i64 { let mut n: i64 = 0; for _i in p..q { n = n + 1; } n }
fn main() -> i64 {
    let x: u64 = 2;
    let t: u64 = 18446744073709551615;
    print(b(x > LOW && AGAIN < x)); // = 1
    print(b(t == -1 as u64)); // = 1
    print(b(t == TOP)); // = 1
    print(pick(t)); // = 2
    print(turns(-1, x)); // = 123
    print(turns(1, x)); // = 3
    print(count(x, -1)); // = 0
    print(count(x, 4)); // = 2
    let low: u64 = 9223372036854775806; let high: u64 = 9223372036854775809;
    print(of_u64(&low, &high)); // = 3
    let from: i64 = -2; let to: i64 = 1;
    print(of_i64(&from, &to)); // = 3
    return 0;
}
"#;

const BELOW: &[&str] = &[
    "fn main() -> i64 {\n    let x: u64 = 7;\n    if x < 0 { return 1; }\n    return 2;\n}\n",
    "fn main() -> i64 {\n    let x: usize = 7;\n    if 0 > x { return 1; }\n    return 2;\n}\n",
    "fn main() -> i64 {\n    let x: u64 = 7;\n    if x - 8 < 0 { return 1; }\n    return 2;\n}\n",
    "import std.vec;\n\nfn main() -> i64 {\n    let w: Vec<u64> = vec_push(vec_new(), 7);\n    \
     if vec_get(w, 0) - 8 < 0 { return 1; }\n    return 2;\n}\n",
    "fn f(x: u64) -> i64 {\n    if x < (0) { 1 } else { 2 }\n}\n\nfn main() -> i64 {\n    \
     return f(7);\n}\n",
];

/// Signed values, narrow unsigned ones and `>` beside 0 have no warning; `x >= 0` has one.
const ACCEPTED: &str = r#"fn main() -> i64 {
    let x: u64 = 7;
    let s: i64 = -7;
    let n: u8 = 7;
    let mut got: i64 = 0;
    if s < 0 { got = got + 1; }
    if 0 > s { got = got + 1; }
    if x >= 0 { got = got + 1; }
    if x <= 0 { got = got + 100; }
    if 0 > n { got = got + 100; }
    print(got); // = 3
    return 0;
}
"#;

fn write(name: &str, source: &str) -> PathBuf {
    let dir = common::scratch_dir(&format!("unsigned_signed_{name}"));
    let path = dir.join(format!("{name}.mind"));
    std::fs::write(&path, source).expect("test program");
    path
}

fn mindc(args: &[&str], path: &Path) -> Output {
    Command::new(common::require_mindc())
        .args(args)
        .arg(path)
        .output()
        .expect("run mindc")
}

fn said(out: &Output) -> String {
    String::from_utf8_lossy(&[&out.stdout[..], &out.stderr[..]].concat()).into_owned()
}

/// The value and the number of a line `print(value); // = number`.
fn marked(line: &str) -> Option<(&str, &str)> {
    let (code, want) = line.split_once("// = ")?;
    let of = code.trim().strip_prefix("print(")?.strip_suffix(");")?;
    Some((of, want))
}

fn build(backend: &str, path: &Path) -> (Output, PathBuf) {
    let bin = path.with_extension(backend);
    let out_arg = format!("--out={}", bin.display());
    let args = [
        "build",
        "--backend",
        backend,
        "--emit=binary",
        "--no-cache",
        &out_arg,
    ];
    (mindc(&args, path), bin)
}

/// The words that the program at `bin` prints.
fn printed(bin: &Path) -> String {
    let ran = Command::new(bin).output().expect("run the program");
    let text = String::from_utf8_lossy(&ran.stdout);
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn marks(source: &str) -> String {
    let want: Vec<&str> = source.lines().filter_map(marked).map(|(_, v)| v).collect();
    assert!(!want.is_empty());
    want.join(" ")
}

fn built(name: &str, source: &str, want: &str) {
    let (done, bin) = build("mlir", &write(name, source));
    assert!(done.status.success(), "{}", said(&done));
    assert_eq!(printed(&bin), want, "build");
}

/// The body of `main` of `source` as a test, each marked `print` as an assertion of its value.
fn tested(name: &str, source: &str) {
    let as_test = source
        .lines()
        .map(|line| match marked(line) {
            Some((of, want)) => format!("    assert(({of}) == {want});"),
            None => line.replace("fn main() -> i64 {", "#[test]\nfn values() {"),
        })
        .collect::<Vec<_>>()
        .join("\n")
        .replace("    return 0;\n}", "}");
    let done = mindc(&["test"], &write(&format!("{name}_test"), &as_test));
    let text = said(&done);
    assert!(done.status.success(), "test: {text}");
    assert!(text.contains("1 passed"), "test: {text}");
}

fn table(name: &str, ty: &str) {
    let source = TABLE.replace(": T", &format!(": {ty}"));
    let source = source.replace("<T>", &format!("<{ty}>"));
    let source = source.replace(", T>", &format!(", {ty}>"));
    let source = source.replace("-> T", &format!("-> {ty}"));
    built(name, &source, &marks(&source));
    tested(name, &source);
}

#[test]
fn a_u64_beside_a_signed_value_answers_for_the_numbers() {
    table("u64", "u64");
}

#[test]
fn a_usize_beside_a_signed_value_answers_for_the_numbers() {
    table("usize", "usize");
}

#[test]
fn each_side_runs_one_time_and_a_narrow_signed_side_is_a_number() {
    built("sides", SIDES, SIDES_OUT);
    tested("sides", SIDES);
}

#[test]
fn a_constant_a_pattern_and_a_range_answer_for_the_numbers() {
    built("places", PLACES, &marks(PLACES));
    tested("places", PLACES);
}

#[test]
fn a_u64_below_zero_is_never_true_and_is_warned() {
    let why = "a `u64` is never below 0; the difference wraps, compare before you subtract";
    for (i, source) in BELOW.iter().enumerate() {
        let path = write(&format!("below_{i}"), source);
        let (done, bin) = build("mlir", &path);
        let test = source.replace("fn main()", "fn score()");
        let test = format!("{test}\n#[test]\nfn t() {{\n    assert score() == 2;\n}}\n");
        let test = mindc(&["test"], &write(&format!("below_{i}_test"), &test));
        for out in [done, mindc(&["check", "--no-fmt"], &path), test] {
            assert!(out.status.success(), "{i}: {}", said(&out));
            assert!(said(&out).contains(why), "{i}: {}", said(&out));
        }
        let ran = Command::new(&bin).status().expect("the program runs");
        assert_eq!(ran.code(), Some(2), "program {i}: `x < 0` is false");
    }
}

#[test]
fn what_can_be_true_is_not_warned() {
    built("accepted", ACCEPTED, &marks(ACCEPTED));
    tested("accepted", ACCEPTED);
}

/// The native back end has no `u64` yet: it must give the answer or say so by name.
#[test]
fn the_native_back_end_is_right_or_refuses() {
    let programs = [
        "fn main() -> i64 {\n    let x: u64 = 7;\n    let m: i64 = -1;\n    \
         if x > m { return 1; }\n    return 2;\n}\n",
        "fn gt(x: u64, m: i64) -> i64 {\n    if x > m { return 1; }\n    return 2;\n}\n\n\
         fn main() -> i64 {\n    return gt(7, -1);\n}\n",
        "fn main() -> i64 {\n    let x: usize = 7;\n    if x > -1 { return 1; }\n    return 2;\n}\n",
        "fn main() -> i64 {\n    let t = 18446744073709551615;\n    \
         if t > -1 { return 1; }\n    return 2;\n}\n",
    ];
    for (i, source) in programs.iter().enumerate() {
        let (done, bin) = build("native", &write(&format!("native_{i}"), source));
        if done.status.success() {
            let ran = Command::new(&bin).status().expect("run the program");
            assert_eq!(ran.code(), Some(1), "program {i}");
        } else {
            let text = said(&done);
            assert!(text.contains("error[backend-native]"), "{i}: {text}");
            assert!(!bin.exists(), "program {i} has no program");
        }
    }
}

/// `t` has the word -1 and the number 18446744073709551615, `h` the word -16, and no type is
/// written for either. A body that reads the number, the text that reads it, and the exit value.
const READ_AS_U64: [(&str, &str, i32); 25] = [
    ("if t > -1 { return 1; } return 2;", "t > -1", 1),
    ("if t <= 0 { return 1; } return 2;", "t <= 0", 2),
    ("if 5 >= h { return 1; } return 2;", "5 >= h", 2),
    ("if t < k { return 1; } return 2;", "t < k", 2),
    ("if t == k { return 1; } return 2;", "t == k", 2),
    ("if k != t { return 1; } return 2;", "k != t", 1),
    ("return (t / 1000000000000000000) as i64;", "t / 1", 18),
    ("return t % 10;", "t % 10", 5),
    ("let n: i64 = 100; return n % t;", "n % t", 100),
    ("return (h >> 60) & 127;", "h >> 60", 15),
    (
        "let f = t as f64; if f > 0.0 { return 1; } return 2;",
        "t as f64",
        1,
    ),
    (
        "for i in 0..t { if i > 3 { return 4; } } return 2;",
        "for i",
        4,
    ),
    (
        "for i in 0..18446744073709551615 { if i > 3 { return 4; } } return 2;",
        "for i",
        4,
    ),
    (
        "for i in 0xFFFFFFFFFFFFFFF0..5 { return 1; } return 2;",
        "for i",
        2,
    ),
    ("let s = t; if s > 0 { return 1; } return 2;", "s > 0", 1),
    (
        "let s = t - 1; if s > 0 { return 1; } return 2;",
        "s > 0",
        1,
    ),
    ("if t - 1 > 0 { return 1; } return 2;", "t - 1 > 0", 1),
    ("if (h ^ 5) > 0 { return 1; } return 2;", "(h ^ 5) > 0", 1),
    ("let b = t > 0; if b { return 1; } return 2;", "t > 0", 1),
    ("if k < 0 && h > 0 { return 1; } return 2;", "h > 0", 1),
    ("assert h > 0; return 1;", "h > 0", 1),
    (
        "let mut s = 5; s = t; if s > 6 { return 1; } return 2;",
        "s > 6",
        1,
    ),
    (
        "let mut s = t; let mut n = 0; while s != 0 { s = s >> 1; n = n + 1; } return n;",
        "s >> 1",
        64,
    ),
    (
        "let (a, b) = (18446744073709551615, 1); if a > b { return 1; } return 2;",
        "a > b",
        1,
    ),
    (
        "if k < 0 { let s = 9223372036854775808; if s > 0 { return 1; } } return 2;",
        "s > 0",
        1,
    ),
];

/// A body that has the same value for the number and for its word.
const READ_AS_BITS: [(&str, i32); 12] = [
    ("if t == 5 { return 1; } return 2;", 2),
    ("if t != 0 { return 1; } return 2;", 1),
    ("if t == 18446744073709551615 { return 1; } return 2;", 1),
    ("return t & 255;", 255),
    ("return (h ^ 5) & 127;", 117),
    ("return (t * 3) & 127;", 125),
    ("if (t as i64) > 0 { return 1; } return 2;", 2),
    ("if (t as u64) > (k as u64) { return 1; } return 2;", 2),
    ("if (h as u64) > (7 as u64) { return 1; } return 2;", 1),
    ("return above(t);", 2),
    ("let n: i64 = 77; return n & h;", 64),
    ("let s: i64 = h; if s > 0 { return 1; } return 2;", 2),
];

/// The native compiler has the 64 bits of such a name and no type. Where the program reads the number
/// it is refused, with the key that 0.10.8 gave and the place, and it is built where the bits do.
// Mutant: no `refuse_unsigned_reads` in `src/build/native_bridge.rs` builds each row of the first
// table; a rule that refuses each `let` of such a number loses the rows of the second one.
#[test]
fn a_number_above_i64_without_a_type_is_right_or_refused_on_the_native_back_end() {
    let program = |body: &str| {
        format!(
            "fn above(n: i64) -> i64 {{\n    if n > 0 {{ return 1; }}\n    \
             return 2;\n}}\n\nfn main() -> i64 {{\n    let t = 18446744073709551615;\n    \
             let h = 0xFFFFFFFFFFFFFFF0;\n    let k: i64 = -1;\n    {body}\n}}\n"
        )
    };
    let exit = |bin: &Path| Command::new(bin).status().expect("run the program").code();
    for (i, (body, read, value)) in READ_AS_U64.iter().enumerate() {
        let source = program(body);
        let path = write(&format!("above_{i}"), &source);
        let (done, bin) = build("mlir", &path);
        assert!(done.status.success(), "{body}: {}", said(&done));
        assert_eq!(exit(&bin), Some(*value), "{body}");
        let (done, bin) = build("native", &path);
        let text = said(&done);
        let line = source.lines().position(|line| line.contains(body)).unwrap() + 1;
        let column = 5 + body.find(read).expect("the body has the text");
        let place = format!("(lane.call.unknown) in fn `main` at line {line}, column {column} ");
        assert!(!done.status.success() && !bin.exists(), "{body}: {text}");
        assert!(text.contains(&place), "{body}: {place}: {text}");
        assert!(text.contains("write `as i64` behind"), "{body}: {text}");
    }
    for (i, (body, value)) in READ_AS_BITS.iter().enumerate() {
        let path = write(&format!("bits_{i}"), &program(body));
        for back in ["mlir", "native"] {
            let (done, bin) = build(back, &path);
            assert!(done.status.success(), "{back}: {body}: {}", said(&done));
            assert_eq!(exit(&bin), Some(*value), "{back}: {body}");
        }
    }
}
