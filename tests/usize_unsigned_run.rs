// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `usize` has no sign: it is `u64` in every form (docs/specs/v1.0.md).
//!
//! One row is one form. It runs at `usize`, at its twin `u64` (the same number) and at `isize`
//! (the signed number), in a shared library of the MLIR build and in `mindc test`. The operands
//! are the arguments `p` and `q` of an exported function: the compiler cannot fold them.
//!
//! Gate: `cargo test --no-default-features --features
//!        "mlir-build std-surface cross-module-imports" --test usize_unsigned_run`

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::{Command, Output};

use common::project_parity::{
    Outcome, assert_both_true, assert_build, assert_refused, build_outcome,
};
use common::{gate, require_mindc, scratch_dir};

/// The module that the rows import.
const LIB: &str = r#"
pub const TOP: {T} = 0 - 1;
pub type Size = {T};
pub struct Box { a: {T} }
pub fn get(p: i64) -> {T} { return p as {T}; }
pub fn over(x: {T}) -> i64 { if x > 5 { return 1; } return 0; }
pub fn make(p: i64) -> Box { return Box { a: p as {T} }; }
"#;

/// Name, declarations, body, `p`, `q`, the number at `usize` and `u64`, the number at `isize`
/// (`-` for a trap, and for a form that the MLIR build refuses at `isize`). `a` is `p as {T}`
/// and `b` is `q as {T}`.
/// -9223372036854775804 is the word of 9223372036854775812, and -1 that of 2^64 - 1.
const ROWS: &str = r#"
-- operators
div @ @ return (a / b) as i64; @ -9223372036854775804 @ 2 @ 4611686018427387906 @ -4611686018427387902
rem @ @ return (a % b) as i64; @ -9223372036854775804 @ 10 @ 2 @ -4
div_literal @ @ return (a / 2) as i64; @ -9223372036854775804 @ 0 @ 4611686018427387906 @ -4611686018427387902
rem_literal @ @ return (a % 10) as i64; @ -9223372036854775804 @ 0 @ 2 @ -4
div_no_overflow @ @ return (a / b) as i64; @ -9223372036854775808 @ -1 @ 0 @ -
rem_no_overflow @ @ return (a % b) as i64; @ -9223372036854775808 @ -1 @ -9223372036854775808 @ -
lt @ @ if a < b { return 1; } return 0; @ -9223372036854775804 @ 2 @ 0 @ 1
le @ @ if a <= b { return 1; } return 0; @ -9223372036854775804 @ 2 @ 0 @ 1
gt @ @ if a > b { return 1; } return 0; @ -9223372036854775804 @ 2 @ 1 @ 0
ge @ @ if a >= b { return 1; } return 0; @ -9223372036854775804 @ 2 @ 1 @ 0
literal_left @ @ if 2 < a { return 1; } return 0; @ -9223372036854775804 @ 0 @ 1 @ 0
shr @ @ return (a >> b) as i64; @ -9223372036854775804 @ 1 @ 4611686018427387906 @ -4611686018427387902
shr_literal @ @ return (a >> 60) as i64; @ -1 @ 0 @ 15 @ -1
complement @ @ return ((~a) >> 60) as i64; @ 0 @ 0 @ 15 @ -1
bitwise @ @ if (a & b) > 5 { return 1; } return 0; @ -1 @ -2 @ 1 @ 0
sum @ @ if (a - 1) > b { return 1; } return 0; @ -1 @ 5 @ 1 @ 0
negative_difference @ @ if a - b < 0 { return 1; } return 0; @ 2 @ 3 @ 0 @ 1
not_found @ @ if a == 0 - 1 { return 1; } return 0; @ -1 @ 0 @ 1 @ 1
group @ @ if (((a))) > (b) { return 1; } return 0; @ -1 @ 5 @ 1 @ 0
logical @ @ if a > b && b < a { return 1; } return 0; @ -1 @ 5 @ 1 @ 0
add @ @ if a + b > 5 { return 1; } return 0; @ -3 @ 1 @ 1 @ 0
mul @ @ if a * b > 5 { return 1; } return 0; @ -3 @ 3 @ 1 @ 0
shl @ @ if (a << b) > 5 { return 1; } return 0; @ -1 @ 1 @ 1 @ 0
bit_or @ @ if (a | b) > 5 { return 1; } return 0; @ -4 @ 1 @ 1 @ 0
bit_xor @ @ if (a ^ b) > 5 { return 1; } return 0; @ -4 @ 1 @ 1 @ 0
ne @ @ if a != b { return 1; } return 0; @ -1 @ 5 @ 1 @ 1
negate @ @ if -a > 5 { return 1; } return 0; @ 1 @ 0 @ 1 @ 0
-- assignment
assign_div @ @ let mut m = a; m = m / b; return m as i64; @ -9223372036854775804 @ 2 @ 4611686018427387906 @ -4611686018427387902
compound_div @ @ let mut m = a; m /= b; return m as i64; @ -9223372036854775804 @ 2 @ 4611686018427387906 @ -4611686018427387902
compound_rem @ @ let mut m: {T} = a; m %= b; return m as i64; @ -9223372036854775804 @ 10 @ 2 @ -4
compound_shr @ @ let mut m: {T} = a; m >>= b; return m as i64; @ -9223372036854775804 @ 1 @ 4611686018427387906 @ -4611686018427387902
assign_open @ @ let mut m = 0; m = m + a; if m > b { return 1; } return 0; @ -1 @ 5 @ 1 @ 0
signed_name @ @ let s: i64 = a as i64; if s < 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 1
-- conversion
to_f64 @ @ return ((a as f64) / 4.0) as i64; @ -9223372036854775804 @ 0 @ 2305843009213693952 @ -2305843009213693952
to_f32 @ @ let f: f32 = a as f32; return ((f as f64) / 4.0) as i64; @ -9223372036854775804 @ 0 @ 2305843009213693952 @ -2305843009213693952
from_f64 @ @ let f: f64 = (p as f64) * 2.0; return (f as {T}) as i64; @ 5000000000000000000 @ 0 @ -8446744073709551616 @ 9223372036854775807
from_f32 @ @ let h: f32 = p as f32; let f: f32 = h + h; return (f as {T}) as i64; @ 4611686018427387904 @ 0 @ -9223372036854775808 @ 9223372036854775807
from_f64_below @ @ let f: f64 = p as f64; return (f as {T}) as i64; @ -7 @ 0 @ 0 @ -7
from_f64_above @ @ let f: f64 = (p as f64) * 64.0; return (f as {T}) as i64; @ 4611686018427387904 @ 0 @ -1 @ 9223372036854775807
from_i8 @ @ let n: i8 = q as i8; if (n as {T}) > 5 { return 1; } return 0; @ 0 @ -1 @ 1 @ 0
from_i32 @ @ let n: i32 = q as i32; if (n as {T}) > 5 { return 1; } return 0; @ 0 @ -1 @ 1 @ 0
from_u8 @ @ let n: u8 = q as u8; return (n as {T}) as i64; @ 0 @ -1 @ 255 @ 255
from_u32 @ @ let n: u32 = q as u32; return (n as {T}) as i64; @ 0 @ -1 @ 4294967295 @ 4294967295
to_i8 @ @ let n: i8 = a as i8; return n as i64; @ -9223372036854775804 @ 0 @ 4 @ 4
to_u16 @ @ let n: u16 = a as u16; return n as i64; @ -9223372036854775804 @ 0 @ 4 @ 4
to_u32 @ @ let n: u32 = a as u32; return n as i64; @ -2 @ 0 @ 4294967294 @ 4294967294
call_cast @ @ if u64(a) > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 1
-- mixed
with_i64 @ @ return (a / q) as i64; @ -9223372036854775804 @ 2 @ 4611686018427387906 @ -4611686018427387902
with_i64_left @ @ if q < a { return 1; } return 0; @ -1 @ 2 @ 1 @ 0
with_u8 @ @ let n: u8 = q as u8; return (a / n) as i64; @ -9223372036854775804 @ 2 @ 4611686018427387906 @ -4611686018427387902
with_u64 @ @ let n: u64 = q as u64; return (a / n) as i64; @ -9223372036854775804 @ 2 @ 4611686018427387906 @ 4611686018427387906
-- control flow
range @ @ let mut n: i64 = 0; for i in b..a { n = n + 1; if n >= 3 { break; } } return n; @ -1 @ 1 @ 3 @ 0
range_over_middle @ @ let mut n: i64 = 0; for i in a..b { n = n + ((i - a) as i64); } return n; @ 9223372036854775806 @ -9223372036854775805 @ 10 @ 0
while_over_middle @ @ let mut i = a; let mut n: i64 = 0; while i < b { n = n + ((i - a) as i64); i = i + 1; } return n; @ 9223372036854775806 @ -9223372036854775805 @ 10 @ 0
range_literals @ @ let mut n: i64 = q; for i in 9223372036854775806..9223372036854775810 { n = n + 1; if i > 9223372036854775807 { n = n + 10; } } return n; @ 0 @ 0 @ 24 @ 24
range_inclusive @ @ let mut n: i64 = q; for i in 9223372036854775806..=9223372036854775809 { n = n + 1; } return n; @ 0 @ 0 @ 4 @ 4
range_to_literal @ @ let mut n: i64 = 0; for i in a..9223372036854775810 { n = n + 1; } return n; @ 9223372036854775806 @ 0 @ 4 @ -
range_nested @ @ let mut n: i64 = 0; for i in a..b { for j in a..b { if j == i { continue; } n = n + 1; } } return n; @ 9223372036854775806 @ -9223372036854775806 @ 12 @ 0
match_guard @ @ return match a { x if x > 5 => 1, _ => 2, }; @ -1 @ 0 @ 1 @ 2
if_value @ @ let v = if q > 0 { a } else { 1 }; if v > 5 { return 1; } return 0; @ -1 @ 1 @ 1 @ 0
match_value @ @ let v = match q { 1 => a, _ => 2, }; if v > 5 { return 1; } return 0; @ -1 @ 1 @ 1 @ 0
block_value @ @ let v = { let w: i64 = 1; a }; if v > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
shadow @ @ let v: i64 = 1; let v: {T} = a; if v > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
-- constants
const_div @ const C1: {T} = 0 - 1; @ return (C1 / b) as i64; @ 0 @ 2 @ 9223372036854775807 @ 0
const_folded @ const C2: {T} = 0 - 1; const C3: {T} = C2 / 2; @ return (C3 as i64) + p; @ 0 @ 0 @ 9223372036854775807 @ 0
const_let @ @ let k: {T} = 0 - 1; return (k / b) as i64; @ 0 @ 2 @ 9223372036854775807 @ 0
suffix @ @ return ((a / 2{T}) as i64) + ((7{T} as i64) * q); @ -9223372036854775804 @ 0 @ 4611686018427387906 @ -4611686018427387902
-- parts of a value
field @ struct Fa { n: i64, a: {T} } @ let s = Fa { n: 1, a: a }; if s.a > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
field_nested @ struct Fb { a: {T} } struct Fc { b: Fb } @ let s = Fc { b: Fb { a: a } }; return (s.b.a % 10) as i64; @ -9223372036854775804 @ 0 @ 2 @ -4
field_let @ struct Fd { a: {T} } @ let s = Fd { a: a }; let v = s.a; if v > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
array @ @ let v: array<{T}> = [a, 3]; if v[0] > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
fixed @ @ let v: [{T}; 2] = [a, b]; if v[0] > v[1] { return 1; } return 0; @ -1 @ 5 @ 1 @ -
each @ @ let v: array<{T}> = [a, 3]; let mut n: i64 = 0; for x in v { if x > 5 { n = n + 1; } } return n; @ -1 @ 0 @ 1 @ 0
slice @ fn sl(v: &[{T}]) -> i64 { if v[0] > 5 { return 1; } return 0; } @ let v: array<{T}> = [a, b]; return sl(v); @ -1 @ 5 @ 1 @ 0
tuple @ @ let t: ({T}, i64) = (a, 1); let (v, w) = t; if v > 5 { return w; } return 0; @ -1 @ 0 @ 1 @ 0
tuple_open @ @ let t = (a, 1); if t.0 > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
option @ fn op(x: {T}) -> Option<{T}> { if x == 0 { return None; } return Some(x); } @ return match op(a) { Some(v) => ((v % 10) as i64), None => 7, }; @ -9223372036854775804 @ 0 @ 2 @ -4
unwrap @ fn ow(x: {T}) -> Option<{T}> { if x == 0 { return None; } return Some(x); } @ if ow(a).unwrap() > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
result_error @ fn re(x: {T}) -> Result<i64, {T}> { if x == 0 { return Ok(1); } return Err(x); } @ return match re(a) { Ok(v) => 7, Err(e) => ((e % 10) as i64), }; @ -9223372036854775804 @ 0 @ 2 @ -4
enum_payload @ enum En { V({T}), W } @ let e = En::V(a); return match e { En::V(v) => ((v % 10) as i64), En::W => 7, }; @ -9223372036854775804 @ 0 @ 2 @ -4
-- functions and names
alias @ type Al = {T}; @ let v: Al = p as Al; if v > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
parameter @ fn pa(x: {T}, y: {T}) -> i64 { return (x / y) as i64; } @ return pa(a, b); @ -9223372036854775804 @ 2 @ 4611686018427387906 @ -4611686018427387902
result @ fn rs(x: i64) -> {T} { return x as {T}; } @ if rs(p) > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
result_let @ fn rl(x: i64) -> {T} { return x as {T}; } @ let v = rl(p); if v > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
generic @ fn id<Q>(x: Q) -> Q { return x; } @ if id(a) > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ -
generic_body @ fn big<Q>(x: Q) -> i64 { if x > 5 { return 1; } return 0; } @ return big(a); @ -1 @ 0 @ 1 @ -
method @ struct Me { a: {T} } fn me_top(s: Me) -> {T} { return s.a; } @ let s = Me { a: a }; if s.top() > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
import_call @ @ if lib_a.get(p) > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
import_parameter @ @ return lib_a.over(a); @ -1 @ 0 @ 1 @ 0
import_const @ @ return (lib_a.TOP / b) as i64; @ 0 @ 2 @ 9223372036854775807 @ 0
import_alias @ @ let v: lib_a.Size = p as {T}; if v > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
import_field @ @ if lib_a.make(p).a > 5 { return 1; } return 0; @ -1 @ 0 @ 1 @ 0
"#;

struct Row {
    name: &'static str,
    decls: &'static str,
    body: &'static str,
    args: [i64; 2],
    /// The number at `usize` and `u64`, then the number at `isize`.
    want: [Option<i64>; 2],
}

fn rows() -> Vec<Row> {
    let lines = ROWS
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with("--"));
    let row = |line: &'static str| {
        let cells: Vec<&str> = line.split('@').map(str::trim).collect();
        let [name, decls, body, p, q, plain, signed] = cells[..] else {
            panic!("a row has seven columns: {line}");
        };
        let number = |text: &str| text.parse::<i64>().expect("a number");
        Row {
            name,
            decls,
            body,
            args: [number(p), number(q)],
            want: [plain, signed].map(|text| (text != "-").then(|| number(text))),
        }
    };
    lines.map(row).collect()
}

fn literal(number: i64) -> String {
    match number {
        i64::MIN => format!("0 - {} - 1", i64::MAX),
        number if number < 0 => format!("0 - {}", -number),
        number => number.to_string(),
    }
}

fn text(out: &Output) -> String {
    let (stdout, stderr) = (&out.stdout, &out.stderr);
    format!(
        "{}{}",
        String::from_utf8_lossy(stdout),
        String::from_utf8_lossy(stderr)
    )
}

/// The project of every row at `ty`. Each test function adds `shift` to the wanted number.
fn project(stem: &str, ty: &str, shift: i64) -> PathBuf {
    let mut main = "import lib_a;\n".to_string();
    for row in rows() {
        let Some(want) = row.want[usize::from(ty == "isize")] else {
            continue;
        };
        let (name, [p, q]) = (row.name, row.args.map(literal));
        let _ = writeln!(
            main,
            "{}\npub fn c_{name}(p: i64, q: i64) -> i64 {{ let a: {{T}} = p as {{T}}; \
             let b: {{T}} = q as {{T}}; {} }}",
            row.decls, row.body
        );
        let want = literal(want.wrapping_add(shift));
        let _ = writeln!(
            main,
            "#[test]\nfn t_{name}() {{ let got: i64 = c_{name}({p}, {q}); \
             let want: i64 = {want}; assert got == want, \"{name}\"; }}"
        );
    }
    let dir = scratch_dir("usize_unsigned").join(format!("{stem}_{ty}"));
    std::fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let manifest =
        "[package]\nname = \"p\"\nversion = \"0.1.0\"\n\n[build]\nentry = \"main.mind\"\n";
    for (file, source) in [
        ("Mind.toml", manifest),
        ("main.mind", &main),
        ("lib_a.mind", LIB),
    ] {
        std::fs::write(dir.join(file), source.replace("{T}", ty)).expect("write the project");
    }
    dir
}

/// The rows that `mindc test` ends with `end`.
fn tested(dir: &PathBuf, end: &str) -> Vec<String> {
    let out = Command::new(require_mindc())
        .args(["test", "main.mind"])
        .current_dir(dir)
        .output()
        .expect("spawn mindc test");
    let log = text(&out);
    let ended = |line: &str| {
        let name = line.strip_prefix("test ")?.strip_suffix(end)?;
        Some(name.trim().rsplit("::t_").next()?.to_string())
    };
    let found: Vec<String> = log.lines().filter_map(ended).collect();
    assert!(log.contains("test result:"), "the tests ran\n{log}");
    found
}

/// Every row at `ty`, in the library and in `mindc test`.
fn run(ty: &str) {
    let dir = project("rows", ty, 0);
    let at = usize::from(ty == "isize");
    let checked = rows().iter().filter(|row| row.want[at].is_some()).count();
    assert!(checked >= 76, "{ty}: {checked} rows");
    let mut faults = Vec::new();
    let passed = tested(&dir, "... ok");
    for row in rows().iter().filter(|row| row.want[at].is_some()) {
        if !passed.iter().any(|name| name == row.name) {
            faults.push(format!("{} at {ty}: wrong in mindc test", row.name));
        }
    }
    let so = dir.join("p.so");
    let out = Command::new(require_mindc())
        .args(["build", "--backend", "mlir", "--emit=cdylib", "--no-cache"])
        .arg(format!("--out={}", so.display()))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc build");
    if gate::compiled(&format!("usize_unsigned_run::{ty}"), &out) {
        // SAFETY: the library was built just now; each `c_` function has this C signature.
        let lib = unsafe { libloading::Library::new(&so) }.expect("load the library");
        for row in rows() {
            let Some(want) = row.want[at] else { continue };
            let symbol = format!("c_{}", row.name);
            let got = unsafe {
                let call = lib.get::<unsafe extern "C" fn(i64, i64) -> i64>(symbol.as_bytes());
                call.expect("a symbol")(row.args[0], row.args[1])
            };
            if got != want {
                faults.push(format!("{} at {ty}: {got} for {want} in MLIR", row.name));
            }
        }
    }
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

#[test]
fn usize_has_no_sign_in_any_form() {
    run("usize");
}

#[test]
fn the_twin_u64_gives_the_same_numbers() {
    run("u64");
}

#[test]
fn the_twin_isize_keeps_its_sign() {
    run("isize");
}

/// The table can fail: a number beside the right one is red in every row.
#[test]
fn a_wrong_number_is_red() {
    let failed = tested(&project("control", "usize", 1), "... FAILED");
    assert_eq!(failed.len(), rows().len());
}

/// A zero divisor stops the program at `usize`. A signed `MIN / -1` is `MIN` and stops nothing.
#[test]
fn the_traps_are_those_of_an_unsigned_division() {
    let program = |ty: &str, p: &str, q: &str| {
        format!(
            "fn d(p: i64, q: i64) -> i64 {{ let a: {ty} = p as {ty}; let b: {ty} = q as {ty}; \
             if a / b == 0 {{ return 1; }} return 0; }}\nfn score() -> i64 {{ return d({p}, {q}); }}"
        )
    };
    let low = literal(i64::MIN);
    assert_build("usize_low", &program("usize", &low, "0 - 1"), &[], 1);
    assert_build("isize_low", &program("isize", &low, "0 - 1"), &[], 0);
    let outcome = build_outcome("usize_zero", &program("usize", "7", "0"), &[]);
    assert!(matches!(outcome, Outcome::Score(79)), "usize_zero: a trap");
}

/// The result of a C function has the declared type once a name of that type holds it, as for a
/// `u64`: `sysconf` answers an unknown name with -1.
#[test]
fn a_result_of_c_in_a_typed_name_has_its_sign() {
    for (ty, want) in [("usize", 1), ("u64", 1), ("isize", 0)] {
        let main = format!(
            "extern \"C\" {{\n    safe fn sysconf(name: i32) -> {ty};\n}}\n\
             fn score() -> i64 {{ let v: {ty} = sysconf(1000000); if v > 5 {{ return 1; }} return 0; }}"
        );
        assert_build(&format!("c_result_{ty}"), &main, &[], want);
    }
}

/// A struct, an enum or a type parameter of the program that is named `usize` is not the builtin.
#[test]
fn a_usize_of_the_program_keeps_its_meaning() {
    for (stem, decls, value) in [
        (
            "own_param",
            "fn f<usize>(a: usize) -> usize { a }",
            "f(0 - 7)",
        ),
        (
            "own_struct",
            "type K = i64;\nstruct usize { a: K }\nfn f(s: usize) -> i64 { s.a }",
            "f(usize { a: 0 - 7 })",
        ),
        (
            "own_enum",
            "enum usize { A(i64), B }\nfn f(s: usize) -> i64 { match s { usize::A(v) => v, usize::B => 0, } }",
            "f(usize::A(0 - 7))",
        ),
    ] {
        let main = format!(
            "{decls}\nfn score() -> i64 {{ let x = {value}; if x < 0 {{ return 1; }} return 0; }}"
        );
        assert_build(stem, &main, &[], 1);
    }
}

/// No number follows the highest one: an inclusive range up to it is refused, never empty.
#[test]
fn an_inclusive_range_up_to_the_highest_number_is_refused() {
    let program = |end: &str| {
        format!(
            "fn score() -> i64 {{ let mut n: i64 = 0; \
             for i in 18446744073709551613..={end} {{ n = n + 1; }} \
             if n == 2 {{ return 1; }} return 0; }}"
        )
    };
    let top = program("18446744073709551615");
    assert_refused("range_top", &top, &[], &["inclusive range"]);
    assert_both_true("range_below", &program("18446744073709551614"), &[]);
}
