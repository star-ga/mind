// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! C defines only the low byte of a `bool` argument. A function that code outside
//! can call keeps one bit of the register, so the rest of it changes nothing.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;

use common::{gate, mindc_bin, scratch_dir};
use libloading::Library;
use libmind::mlir::{Unit, lower_ir_to_mlir_with_entry};
use std::process::Command;

const TARGET: &str = "bool_argument_run";

const LIBRARY: &str = "
type Flag = bool;
pub fn pick(b: bool) -> i64 { if b { return 1; } return 2; }
pub fn pick_alias(b: Flag) -> i64 { if b { return 1; } return 2; }
pub fn same(b: bool) -> bool { b }
pub fn two(a: bool, n: i64, b: bool) -> i64 {
    let mut r: i64 = 0;
    if a { r = n; }
    if b { r = r + 100; }
    r
}
pub fn inner(n: i64) -> i64 { pick(n > 0) * 10 + pick(n > 5) }
pub fn from_number(n: i64) -> i64 { pick(n & 4) * 10 + pick(n) }
";

/// Whole registers as a caller can leave them. The value of the `bool` is the low bit.
const REGISTERS: [(u64, bool); 9] = [
    (0, false),
    (1, true),
    (0x100, false),
    (0xff00, false),
    (0xff01, true),
    (0xffff_fffe, false),
    (0x8000_0000_0000_0000, false),
    (0xffff_ffff_0000_0001, true),
    (u64::MAX, true),
];

#[test]
fn a_shared_library_keeps_one_bit_of_each_bool_register() {
    let dir = scratch_dir(TARGET);
    std::fs::write(dir.join("flags.mind"), LIBRARY).expect("write library");
    let out = dir.join("libflags.so");
    let build = Command::new(mindc_bin())
        .args(["flags.mind", "--emit-shared", out.to_str().expect("name")])
        .current_dir(&dir)
        .output()
        .expect("spawn mindc");
    if !gate::compiled(TARGET, &build) {
        return;
    }
    // SAFETY: the library was built by this test; it has no code that runs at load.
    let lib = unsafe { Library::new(&out) }.expect("load library");
    type One = extern "C" fn(u64) -> i64;
    type Two = extern "C" fn(u64, i64, u64) -> i64;
    // SAFETY: each `bool` is passed as the whole register that holds it, which
    // is what the test is about; the other types are the ones of the source.
    let (pick, alias, same, two, inner) = unsafe {
        (
            lib.get::<One>(b"pick").expect("pick"),
            lib.get::<One>(b"pick_alias").expect("pick_alias"),
            lib.get::<One>(b"same").expect("same"),
            lib.get::<Two>(b"two").expect("two"),
            lib.get::<extern "C" fn(i64) -> i64>(b"inner")
                .expect("inner"),
        )
    };
    let mut wrong = Vec::new();
    for (register, value) in REGISTERS {
        let branch = if value { 1 } else { 2 };
        let got = (pick(register), alias(register), same(register));
        if got != (branch, branch, i64::from(value)) {
            wrong.push(format!("{register:#x}: {got:?}"));
        }
        for (other, second) in REGISTERS {
            let right = i64::from(value) * 7 + i64::from(second) * 100;
            let got = two(register, 7, other);
            if got != right {
                wrong.push(format!("two({register:#x}, 7, {other:#x}) = {got}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    // Calls inside the library give the values that they gave before.
    assert_eq!((inner(0), inner(3), inner(9)), (22, 12, 11));
    // SAFETY: the symbol has the type that the source above writes.
    let from = unsafe { lib.get::<extern "C" fn(i64) -> i64>(b"from_number") }.expect("from");
    assert_eq!(
        (from(6), from(2), from(256), from(0), from(-4)),
        (11, 21, 21, 22, 11)
    );
}

/// The text of the function `name` in `text`.
fn function<'a>(text: &'a str, name: &str) -> &'a str {
    let from = text
        .find(&format!("func.func @{name}("))
        .unwrap_or_else(|| panic!("no function {name} in:\n{text}"));
    let to = text[from..].find("\n  }").expect("end of the function");
    &text[from..from + to]
}

#[test]
fn only_a_function_that_code_outside_can_call_has_the_step() {
    let source = "export { shown }
fn hidden(b: bool) -> i64 { if b { return 1; } return 2; }
pub fn shown(b: bool) -> i64 { if b { return 3; } return 4; }
fn main() -> i64 { hidden(true) + shown(false) }
";
    let ir = libmind::compile_source(source, &libmind::CompileOptions::default())
        .expect("compile")
        .ir;
    for (unit, hidden) in [(Unit::Executable, 0), (Unit::Entry, 1), (Unit::Library, 1)] {
        let text = lower_ir_to_mlir_with_entry(&ir, unit).expect("lower").text;
        let steps = |name| function(&text, name).matches("arith.andi %barg").count();
        assert_eq!((steps("hidden"), steps("shown")), (hidden, 1), "{unit:?}");
    }
}

/// Integers that a program gives to a `bool` parameter: each nonzero one is true.
/// `[[WIDE]]` stands for the forms that the native build does not take.
const CALLER: &str = "export { pick }
[[TYPES]]
fn pick(b: bool) -> i64 { if b { return 1; } return 2; }
fn mid(b: bool) -> i64 { return pick(b); }
fn four(n: i64) -> i64 { return n & 4; }
fn main() -> i64 {
    let six: i64 = 6;
    let two: i64 = 2;
    let big: i64 = 256;
    let none: i64 = 0;
    let neg: i64 = 0 - 4;
    let mut bad: i64 = 0;
    if pick(six & 4) != 1 { bad = bad + 1; }
    if pick(two) != 1 { bad = bad + 1; }
    if pick(big) != 1 { bad = bad + 1; }
    if pick(none) != 2 { bad = bad + 1; }
    if pick(neg) != 1 { bad = bad + 1; }
    if pick(two > 1) != 1 { bad = bad + 1; }
    if mid(six & 4) != 1 { bad = bad + 1; }
    if pick(four(six)) != 1 { bad = bad + 1; }
[[WIDE]]    return bad;
}
";

const TYPES: &str = "struct Cell { v: i64 }";
const WIDE: &str = "    let cell: Cell = Cell { v: 4 };
    let items: [i64; 2] = [0, 4];
    if pick(cell.v) != 1 { bad = bad + 1; }
    if pick(items[1]) != 1 { bad = bad + 1; }
";

const UTIL: &str = "pub fn pick(b: bool) -> i64 { if b { return 1; } return 2; }\n";
const ACROSS: &str = "use util;
fn main() -> i64 {
    let six: i64 = 6;
    let none: i64 = 0;
    let mut bad: i64 = 0;
    if util.pick(six & 4) != 1 { bad = bad + 1; }
    if util.pick(none) != 2 { bad = bad + 1; }
    if util.pick(six > 1) != 1 { bad = bad + 1; }
    return bad;
}
";

/// The exit status of the executable that `backend` builds from `files`: the
/// number of wrong values. `None` is a missing tool.
fn wrong(name: &str, files: &[(&str, &str)], backend: &str) -> Option<i32> {
    let dir = scratch_dir(TARGET).join(format!("{name}_{backend}"));
    std::fs::create_dir_all(&dir).expect("project folder");
    let manifest =
        "[package]\nname = \"p\"\nversion = \"0.0.1\"\n\n[build]\nentry = \"main.mind\"\n";
    std::fs::write(dir.join("Mind.toml"), manifest).expect("write manifest");
    for (file, text) in files {
        std::fs::write(dir.join(file), text).expect("write source");
    }
    let build = Command::new(mindc_bin())
        .args(["build", "--emit=binary", "--no-cache", "--out=program"])
        .arg(format!("--backend={backend}"))
        .current_dir(&dir)
        .output()
        .expect("spawn mindc");
    if !gate::compiled(TARGET, &build) {
        return None;
    }
    let run = Command::new(dir.join("program")).status().expect("run");
    Some(run.code().expect("exit status"))
}

#[test]
fn a_nonzero_integer_given_to_a_bool_stays_true() {
    let program = |types, wide| CALLER.replace("[[TYPES]]", types).replace("[[WIDE]]", wide);
    let whole = program(TYPES, WIDE);
    let Some(got) = wrong("whole", &[("main.mind", &whole)], "mlir") else {
        return;
    };
    assert_eq!(got, 0, "one file");
    let across = [("main.mind", ACROSS), ("util.mind", UTIL)];
    assert_eq!(wrong("across", &across, "mlir"), Some(0), "two files");
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        let plain = program("", "");
        for backend in ["mlir", "native"] {
            let got = wrong("plain", &[("main.mind", &plain)], backend);
            assert_eq!(got, Some(0), "{backend}");
        }
    }
}

/// The value of a comparison stands beside a `bool` parameter: one is a bit, the other one a word.
/// Before, the MLIR route ended in an error of mlir-opt.
#[test]
fn a_comparison_beside_a_bool_parameter_is_a_comparison() {
    let two = |f: &str, args: [&str; 2]| {
        format!(
            "{f}\nfn main() -> i64 {{ print(f({}) as i64); print(f({}) as i64); return 0; }}\n",
            args[0], args[1]
        )
    };
    let rows = [
        (
            "chain",
            "fn f(a: i64, b: i64, c: bool) -> bool { return a == b == c; }",
            ["3, 3, true", "3, 4, true"],
        ),
        (
            "not_equal",
            "fn f(a: i64, b: i64, c: bool) -> bool { return a != b != c; }",
            ["1, 2, false", "1, 2, true"],
        ),
        (
            "not",
            "fn f(c: bool, d: bool) -> bool { return !c == d; }",
            ["false, true", "true, true"],
        ),
        (
            "not_below",
            "fn f(c: bool, a: i64) -> bool { return c == !(a < 2); }",
            ["true, 3", "true, 1"],
        ),
        (
            "float",
            "fn f(c: bool, x: f64) -> bool { return c == (x < 1.0); }",
            ["true, 0.5", "true, 1.5"],
        ),
    ];
    for (row, function, args) in rows {
        common::name_rows::both(
            &format!("bool_beside_{row}"),
            &two(function, args),
            &[],
            "1 0",
        );
    }
}
