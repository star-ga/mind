// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `/` and `%` at every integer width. The least value of a signed type divided by -1 is the
//! least value, and its remainder by -1 is 0; a zero divisor is the trap. An unsigned type has no
//! such edge: its greatest value is an ordinary divisor. One table, in the MLIR executable, in
//! the shared library, in `mindc test` and in `mind eval`; each pair of operands comes from
//! memory that the compiler can not know, and again as constants. Then each other place.

use super::*;
use crate::common::project_parity::assert_both;
#[path = "bools.rs"]
mod bools;
#[path = "forms.rs"]
mod forms;
#[path = "programs.rs"]
mod programs;
#[cfg(feature = "cross-module-imports")]
use programs::program;
use programs::{WAITING, program_of, sources, waits};

/// One division: the function `r<at>(k)` holds it, and `k` is 0 at run time.
struct Row {
    name: String,
    source: String,
    want: Out,
}

/// `v` as a literal of a type that can hold it.
fn typed(v: i128) -> String {
    match v {
        v if v == i128::from(i64::MIN) => "(-9223372036854775807 - 1)".to_string(),
        v => v.to_string(),
    }
}

/// The 64 bits of `v`, as an `i64` literal.
fn bits(v: i128) -> String {
    typed(i128::from(v as i64))
}

/// `v` in `width` bits: the value that a slot of the type holds.
fn wrap(v: i128, width: u32, signed: bool) -> i128 {
    let low = v & ((1i128 << width) - 1);
    if signed && low >> (width - 1) == 1 {
        low - (1i128 << width)
    } else {
        low
    }
}

/// The rule in 128 bits, where no quotient overflows. Independent of every engine.
fn wanted(op: char, a: i128, b: i128, width: u32, signed: bool) -> Out {
    if b == 0 {
        return Out::Trap;
    }
    let exact = if op == '/' { a / b } else { a % b };
    Out::Val(wrap(exact, width, signed) as i64)
}

fn rows() -> Vec<Row> {
    let mut rows = Vec::new();
    for (ty, width, signed) in [
        ("i8", 8, true),
        ("i16", 16, true),
        ("i32", 32, true),
        ("i64", 64, true),
        ("isize", 64, true),
        ("u8", 8, false),
        ("u16", 16, false),
        ("u32", 32, false),
        ("u64", 64, false),
        ("usize", 64, false),
    ] {
        let (min, max) = (-(1i128 << (width - 1)), (1i128 << width) - 1);
        let signed_pairs = [
            (min, -1),
            (min, 1),
            (min, min),
            (min, 0),
            (min + 1, -1),
            (-1, -1),
            (0, -1),
            (1, -1),
            (7, -2),
            (-7, 2),
            (-1, 0),
            (0, 0),
        ];
        let unsigned_pairs = [
            (max, max),
            (max, 1),
            (0, max),
            (7, 2),
            (max, 0),
            (0, 0),
            (max / 2 + 1, max),
            (max, 2),
        ];
        // The last two have the top bit set and differ by signedness: not in this table for `usize`.
        let unsigned_pairs = &unsigned_pairs[..if ty == "usize" { 6 } else { 8 }];
        let pairs = [unsigned_pairs, &signed_pairs][usize::from(signed)];
        for (op, (a, b)) in ['/', '%']
            .into_iter()
            .flat_map(|op| pairs.iter().map(move |&pair| (op, pair)))
        {
            for unknown in [true, false] {
                let (at, name) = (rows.len(), format!("{ty} {a} {op} {b}"));
                let side = |v| match unknown {
                    true => format!("({} + k) as {ty}", bits(v)),
                    false => typed(v),
                };
                let (left, right) = (side(a), side(b));
                rows.push(Row {
                    name: format!("{name}, {}", if unknown { "memory" } else { "constants" }),
                    source: format!(
                        "fn r{at}(k: i64) -> i64 {{ let a: {ty} = {left}; let b: {ty} = {right}; \
                         let q: {ty} = a {op} b; return q as i64; }}\n"
                    ),
                    want: wanted(op, a, b, width, signed),
                });
            }
        }
    }
    rows.extend(bools::rows(rows.len()));
    rows.extend(forms::rows(rows.len()));
    rows
}

fn write_program(label: &str, text: &str) -> PathBuf {
    let dir = scratch(label);
    fs::create_dir_all(dir.join(".git")).expect("project boundary");
    let path = dir.join("main.mind");
    fs::write(&path, text).expect("write the table");
    path
}

/// Compare the values that `got` lists, in the order of the table, and name each wrong row.
fn check_values(engine: &str, rows: &[Row], got: &str) {
    let valued: Vec<&Row> = rows.iter().filter(|row| row.want != Out::Trap).collect();
    let got: Vec<&str> = got.lines().collect();
    assert_eq!(got.len(), valued.len(), "{engine}: one value for each row");
    let wrong: Vec<String> = valued
        .iter()
        .zip(got)
        .filter(|(row, got)| got.parse().map(Out::Val) != Ok(row.want.clone()))
        .map(|(row, got)| format!("{}: want {:?}, got {got}", row.name, row.want))
        .collect();
    assert!(wrong.is_empty(), "{engine}:\n{}", wrong.join("\n"));
}

/// Controls of the oracle: values worked out by hand, and the size of the table.
#[test]
fn the_table_holds_the_edges() {
    for (op, a, width, want) in [
        ('/', -128, 8, -128),
        ('/', -32768, 16, -32768),
        ('/', -2147483648, 32, -2147483648),
        ('/', i128::from(i64::MIN), 64, i64::MIN),
        ('%', i128::from(i64::MIN), 64, 0),
        ('%', -128, 8, 0),
        ('/', 7, 64, -7),
    ] {
        let got = wanted(op, a, -1, width, true);
        assert_eq!(got, Out::Val(want), "{a} {op} -1");
    }
    assert_eq!(wanted('/', 255, 255, 8, false), Out::Val(1));
    assert_eq!(wanted('%', 200, 0, 8, false), Out::Trap);
    let rows = rows();
    let traps = rows.iter().filter(|row| row.want == Out::Trap).count();
    assert_eq!((rows.len(), traps), (588, 170), "rows and traps");
}

/// Mutants: the trap on the least value by -1 again; no substitute for the divisor -1.
/// The type of a call is read with the table of the modules.
#[cfg(feature = "cross-module-imports")]
#[test]
fn every_width_in_the_executable() {
    let rows = rows();
    let main = write_program("edges_exe", &program(&rows));
    let exe = main.with_file_name("p.bin");
    let _ = fs::remove_file(&exe);
    let built = Command::new(common::require_mindc())
        .args(["build", "--backend=mlir", "--emit=binary", "--no-cache"])
        .arg(format!("--out={}", exe.display()))
        .arg(&main)
        .output()
        .expect("spawn mindc build");
    if !common::gate::compiled("div_trap_engine_parity::edges_exe", &built) {
        return;
    }
    let ran = Command::new(&exe).output().expect("run the values");
    let shown = String::from_utf8_lossy(&ran.stdout).to_string();
    assert_eq!(ran.status.code(), Some(0), "after:\n{shown}");
    check_values("executable", &rows, &shown);
    for (at, row) in rows.iter().enumerate() {
        if row.want == Out::Trap {
            let ran = Command::new(&exe)
                .args(vec!["x"; at + 1])
                .output()
                .expect("run a trap");
            assert_eq!(ran.status.code(), Some(79), "{}", row.name);
            assert!(ran.stdout.is_empty(), "{}: nothing more", row.name);
        }
    }
}

/// The same rows through `row(at, 0)` of the shared library; a trap runs in a child.
#[test]
fn every_width_in_the_shared_library() {
    let rows = rows();
    let (waiting, built): (Vec<usize>, Vec<usize>) =
        (0..rows.len()).partition(|&at| waits(&rows[at]));
    assert_eq!(waiting.len(), WAITING, "the rows that wait");
    programs::assert_library_refuses(&rows, &waiting);
    let text = program_of(&rows, &built);
    let text = &text[..text.find("fn main(").expect("an entry")];
    let main = write_program("edges_so", text);
    let library = main.with_file_name("p.so");
    let _ = fs::remove_file(&library);
    let built = Command::new(common::require_mindc())
        .arg(&main)
        .arg("--emit-shared")
        .arg(&library)
        .output()
        .expect("spawn mindc");
    if !common::gate::compiled("div_trap_engine_parity::edges_so", &built) {
        return;
    }
    let rows: Vec<Row> = rows.into_iter().filter(|row| !waits(row)).collect();
    let traps: Vec<String> = rows
        .iter()
        .map(|row| i32::from(row.want == Out::Trap).to_string())
        .collect();
    let driver = format!(
        "import ctypes, os\n\
         row = ctypes.CDLL(r'{}').row\n\
         row.restype, row.argtypes = ctypes.c_int64, [ctypes.c_int64] * 2\n\
         for at, trap in enumerate([{}]):\n    \
         if not trap:\n        print(row(at, 0), flush=True)\n        continue\n    \
         child = os.fork()\n    \
         if child == 0:\n        row(at, 0)\n        os._exit(1)\n    \
         status = os.waitpid(child, 0)[1]\n    \
         assert status == 79 << 8, (at, status)\n",
        library.display(),
        traps.join(",")
    );
    let ran = Command::new("python3")
        .args(["-c", &driver])
        .output()
        .expect("spawn python3");
    let faults = String::from_utf8_lossy(&ran.stderr).to_string();
    assert!(ran.status.success(), "{faults}");
    check_values("library", &rows, &String::from_utf8_lossy(&ran.stdout));
}

/// `mindc test`: a row with a value passes with it and fails with the next one; a trap fails with
/// the text of the trap.
#[test]
fn every_width_in_the_test_runner() {
    let rows = rows();
    let mut text = sources(&rows);
    for (at, row) in rows.iter().enumerate() {
        let want = match row.want {
            Out::Val(v) => v,
            _ => 0,
        };
        for (kind, want) in [("right", want), ("wrong", want ^ 1)] {
            text += &format!(
                "#[test]\nfn {kind}_{at}() {{ let got: i64 = r{at}(0); assert got == {}, \"value\"; }}\n",
                lit(want)
            );
        }
    }
    let main = write_program("edges_test", &text);
    let ran = Command::new(common::require_mindc())
        .arg("test")
        .arg(&main)
        .output()
        .expect("spawn mindc test");
    let log = String::from_utf8_lossy(&ran.stdout).to_string();
    let faults = String::from_utf8_lossy(&ran.stderr);
    assert_eq!(ran.status.code(), Some(1), "{faults}");
    for (at, row) in rows.iter().enumerate() {
        let verdict = |kind: &str, result: &str| {
            assert!(
                log.contains(&format!("::{kind}_{at} ... {result}\n")),
                "{}: {kind} must be {result}",
                row.name
            );
        };
        verdict("wrong", "FAILED");
        if row.want == Out::Trap {
            verdict("right", "FAILED");
            let text = format!("::right_{at} ----\ndivision by zero\n");
            assert!(log.contains(&text), "{}: the text of the trap", row.name);
        } else {
            verdict("right", "ok");
        }
    }
}

/// `mind eval` prints the value, or ends with the status of the trap and prints nothing.
#[test]
fn every_width_in_the_evaluation_command() {
    let rows = rows();
    let one = |at: usize, row: &Row| {
        let ran = Command::new(common::mind_bin())
            .args(["eval", &format!("{}r{at}(0)", row.source)])
            .output()
            .expect("spawn mind eval");
        let shown = String::from_utf8_lossy(&ran.stdout).to_string();
        match (ran.status.code(), shown.lines().next().map(str::parse)) {
            (Some(79), None) => Out::Trap,
            (Some(0), Some(Ok(value))) => Out::Val(value),
            (status, _) => Out::Other(format!("{status:?} {shown}")),
        }
    };
    let wrong: Vec<String> = rows
        .iter()
        .enumerate()
        .filter(|(_, row)| !waits(row))
        .map(|(at, row)| (row, one(at, row)))
        .filter(|(row, got)| *got != row.want)
        .map(|(row, got)| format!("{}: want {:?}, got {got:?}", row.name, row.want))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(
        programs::assert_eval_refuses(&rows),
        WAITING,
        "the rows that wait"
    );
}

/// Each other place that divides. A bit of the score is one place, so a wrong score names it.
/// One place is a function of another file.
#[cfg(feature = "cross-module-imports")]
#[test]
fn every_place_that_divides() {
    let main = "\
import helper;
const LEAST: i64 = -9223372036854775808;
const QUOTIENT: i64 = -9223372036854775808 / -1;
const REST: i64 = -9223372036854775808 % -1;
const TABLE: [i64; 2] = [-9223372036854775808 / -1, 5];
struct Pair { a: i64, b: i64 }
fn least(k: i64) -> i64 { return LEAST + k; }
fn compound(k: i64) -> i64 {
    let mut q: i64 = least(k);
    let mut r: i64 = least(k);
    q /= k - 1;
    r %= k - 1;
    if q == LEAST && r == 0 { return 1; }
    return 0;
}
fn constants() -> i64 {
    if QUOTIENT == LEAST && REST == 0 { return 1; }
    return 0;
}
fn elements(k: i64) -> i64 {
    let here: [i64; 2] = [least(k) / (k - 1), least(k) % (k - 1)];
    if TABLE[0] == LEAST && here[0] == LEAST && here[1] == 0 { return 1; }
    return 0;
}
fn places(k: i64) -> i64 {
    let xs: [i64; 3] = [10, 20, 30];
    let mut sum: i64 = 0;
    for i in least(k) % (k - 1)..2 { sum = sum + xs[i + least(k) % (k - 1)]; }
    if sum == 30 { return 1; }
    return 0;
}
fn field(k: i64) -> i64 {
    let p: Pair = Pair { a: least(k), b: k - 1 };
    if p.a / p.b == LEAST && p.a % p.b == 0 { return 1; }
    return 0;
}
fn imported(k: i64) -> i64 {
    if helper.quotient(least(k), k - 1) == LEAST && helper.rest(least(k), k - 1) == 0 { return 1; }
    return 0;
}
fn loops(k: i64) -> i64 {
    let mut left: i64 = 3; let mut value: i64 = least(k);
    while left > value % (k - 1) { value = value / (k - 1); left = left - 1; }
    if value == LEAST { return 1; } return 0;
}
fn score() -> i64 {
    let k: i64 = 0; return compound(k) + 2 * constants() + 4 * elements(k) + 8 * places(k) + 16 * field(k)
        + 32 * imported(k) + 64 * loops(k);
}";
    let helper = "\
pub fn quotient(a: i64, b: i64) -> i64 { return a / b; } pub fn rest(a: i64, b: i64) -> i64 { return a % b; }
";
    assert_both("division_places", main, &[("helper", helper)], 127);
}
