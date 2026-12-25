// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The accesses of the standard containers with an index and a length that only the run knows,
//! and the counts of `std.blas`.

use super::{BUF, OOB_CODE, build_and_run_args, common, mindc_bin};
use std::path::Path;
use std::process::Command;

/// The container accesses that ask the runtime for an element: how the program
/// makes the container `c` of `n` elements, the type of `c`, the access, and the
/// value of the last element (an access with no value of its own gives 40).
const CONTAINER_ACCESSES: [(&str, &str, &str, &str, i64); 11] = [
    ("vec_get", VEC, "Vec", "let x: i64 = vec_get(c, i);", 40),
    (
        "vec_get, result not used",
        VEC,
        "Vec",
        "let _y: i64 = vec_get(c, i);\n    let x: i64 = 40;",
        0,
    ),
    (
        "vec_set",
        VEC,
        "Vec",
        "let _y: i64 = vec_set(c, i, 9);\n    let x: i64 = 40;",
        0,
    ),
    (
        "string_get_byte",
        STRING,
        "String",
        "let x: i64 = string_get_byte(c, i);",
        40,
    ),
    (
        "map_key_at",
        MAP,
        "Map",
        "let x: i64 = map_key_at(c, i);",
        40,
    ),
    (
        "map_value_at",
        MAP,
        "Map",
        "let x: i64 = map_value_at(c, i);",
        60,
    ),
    ("a[i]", ARRAY, "array<i64>", "let x: i64 = c[i];", 40),
    (
        "a[i] = v",
        ARRAY,
        "array<i64>",
        "c[i] = 9;\n    let x: i64 = 40;",
        0,
    ),
    (
        "a.get(i)",
        ARRAY,
        "array<i64>",
        "let x: i64 = c.get(i);",
        40,
    ),
    (
        "a.set(i, v)",
        ARRAY,
        "array<i64>",
        "c.set(i, 9);\n    let x: i64 = 40;",
        0,
    ),
    ("slice s[i]", ARRAY, "&[i64]", "let x: i64 = c[i];", 40),
];
const VEC: &str = "let mut c: Vec = vec_new();|c = vec_push(c, 40 + k);";
const STRING: &str = "let mut c: String = \"\";|c = string_push_byte(c, 40 + k);";
const MAP: &str = "let mut c: Map = map_new();|c = map_insert(c, 40 + k, 60 + k);";
const ARRAY: &str = "let mut c: array<i64> = [];|c.push(40 + k);";

/// An access to a container of the standard library with an index outside
/// `0..len` is the same bounds stop: exit 77, `E6001` on stderr, no later step and no
/// value of `main`. `len` counts, not the capacity: (3, 3) and (5, 5) lie
/// inside of the allocation. The number of elements and the index come from
/// stdin, so one artifact runs every case and nothing can be folded.
#[test]
fn container_index_outside_is_the_same_bounds_stop() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let inside: [(i64, i64); 4] = [(3, 0), (3, 2), (4, 3), (5, 4)];
    let outside: [(i64, i64); 11] = [
        (3, 3),
        (3, 4),
        (4, 4),
        (5, 5),
        (5, 8),
        (3, -1),
        (3, i64::MIN),
        (3, 1 << 32),
        (3, 1 << 61),
        (0, 0),
        (0, -1),
    ];
    for (at, (name, make, ty, access, first)) in CONTAINER_ACCESSES.iter().enumerate() {
        let (new, push) = make.split_once('|').expect("new and push");
        let src = format!(
            "fn work(c: {ty}, i: i64) -> i64 {{\n    {access}\n    print(555);\n    return x;\n}}\n\n\
             fn main() -> i64 {{\n    let b: i64 = __mind_alloc(16);\n    \
             if __mind_read(0, b, 16, 0 - 1) != 16 {{\n        return 9;\n    }}\n    \
             let n: i64 = __mind_load_i64(b);\n    let i: i64 = __mind_load_i64(b + 8);\n    \
             {new}\n    let mut k: i64 = 0;\n    while k < n {{\n        {push}\n        k = k + 1;\n    }}\n    \
             print(111);\n    let r: i64 = work(c, i);\n    print(666);\n    return r;\n}}\n"
        );
        let exe = build_container_program(&mindc, &src, at);
        for (n, i) in inside {
            let want = if *first == 0 { 40 } else { first + i };
            let (code, out, err) = run_with_words(&exe, [n, i]);
            assert_eq!(code, Some(want as i32), "{name}: len {n}, index {i}: {err}");
            assert!(out.contains("555") && out.contains("666"), "{name}: {out}");
        }
        for (n, i) in outside {
            let (code, out, err) = run_with_words(&exe, [n, i]);
            assert_eq!(code, Some(OOB_CODE), "{name}: len {n}, index {i}: {out}");
            assert_eq!(out.trim_end(), "111", "{name}: len {n}, index {i}");
            assert_eq!(
                err, "error[E6001]: index out of bounds\n",
                "{name}: len {n}, index {i}"
            );
        }
    }
}

/// The accesses through a record that the program writes by hand over a right
/// container `c` of the elements 40 and 41: the container, the record `r` with
/// the length `n`, its type, the access, and its value at index 0 and the step
/// from one index to the next.
#[rustfmt::skip]
const RECORD_ACCESSES: [(&str, &str, &str, &str, &str, i64, i64); 6] = [
    ("vec_get", VEC, VEC_RECORD, "Vec", "let x: i64 = vec_get(c, i);", 40, 1),
    ("vec_set", VEC, VEC_RECORD, "Vec", "let _y: i64 = vec_set(c, i, 9);\n    let x: i64 = 40;", 40, 0),
    ("c.get(i)", VEC, VEC_RECORD, "Vec", "let x: i64 = c.get(i);", 40, 1),
    ("string_get_byte", STRING, STRING_RECORD, "String", "let x: i64 = string_get_byte(c, i);", 40, 1),
    ("map_key_at", MAP, MAP_RECORD, "Map", "let x: i64 = map_key_at(c, i);", 40, 1),
    ("map_value_at", MAP, MAP_RECORD, "Map", "let x: i64 = map_value_at(c, i);", 60, 1),
];
const VEC_RECORD: &str = "Vec { addr: vec_addr(c), len: n, cap: 4 }";
const STRING_RECORD: &str = "String { addr: string_addr(c), len: n, cap: 0 }";
const MAP_RECORD: &str =
    "Map { keys_addr: map_keys_addr(c), vals_addr: map_vals_addr(c), len: n, cap: 4 }";

/// A negative length has no index at all: every access to such a record is the
/// bounds stop, for a negative index and for every other one.
#[test]
fn record_of_a_negative_length_has_no_index() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped(
            "array_oob_trap_run",
            "array-oob-trap: mindc not found; skipping",
        );
        return;
    }
    let inside: [(i64, i64); 2] = [(2, 0), (2, 1)];
    #[rustfmt::skip]
    let outside: [(i64, i64); 7] =
        [(-1, 1), (-1, -3), (-1, 0), (i64::MIN, 0), (i64::MIN, i64::MAX), (0, 0), (2, 2)];
    let mut wrong = Vec::new();
    for (at, (name, make, record, ty, access, first, step)) in RECORD_ACCESSES.iter().enumerate() {
        let (new, push) = make.split_once('|').expect("new and push");
        let src = format!(
            "fn work(c: {ty}, i: i64) -> i64 {{\n    {access}\n    print(555);\n    return x;\n}}\n\n\
             fn main() -> i64 {{\n    let b: i64 = __mind_alloc(16);\n    \
             if __mind_read(0, b, 16, 0 - 1) != 16 {{\n        return 9;\n    }}\n    \
             let n: i64 = __mind_load_i64(b);\n    let i: i64 = __mind_load_i64(b + 8);\n    \
             {new}\n    let mut k: i64 = 0;\n    while k < 2 {{\n        {push}\n        k = k + 1;\n    }}\n    \
             let r: {ty} = {record};\n    \
             print(111);\n    let v: i64 = work(r, i);\n    print(666);\n    return v;\n}}\n"
        );
        let exe = build_container_program(&mindc, &src, 100 + at);
        for (n, i) in inside {
            let want = (first + step * i) as i32;
            let (code, out, err) = run_with_words(&exe, [n, i]);
            assert_eq!(code, Some(want), "{name}: len {n}, index {i}: {err}");
            assert!(out.contains("555") && out.contains("666"), "{name}: {out}");
        }
        for (n, i) in outside {
            let (code, out, err) = run_with_words(&exe, [n, i]);
            let stopped = code == Some(OOB_CODE)
                && out.trim_end() == "111"
                && err == "error[E6001]: index out of bounds\n";
            if !stopped {
                wrong.push(format!(
                    "{name}: len {n}, index {i}: {code:?} {out:?} {err:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "no stop:\n{}", wrong.join("\n"));
}

fn build_container_program(mindc: &Path, src: &str, at: usize) -> std::path::PathBuf {
    let dir = common::scratch_dir("array_oob_trap_run").join(format!("mind_container_{at}"));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    let (srcf, exe) = (dir.join("main.mind"), dir.join("p.bin"));
    std::fs::write(&srcf, src).expect("write src");
    let built = Command::new(mindc)
        .args(["build", "--backend=mlir", "--emit=binary"])
        .arg(format!("--out={}", exe.display()))
        .arg(&srcf)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()
        .expect("run mindc build");
    let log = String::from_utf8_lossy(&built.stderr);
    assert!(built.status.success() && exe.exists(), "{src}\n{log}");
    exe
}

/// Run `exe` with two i64 words on stdin: exit status, stdout, stderr.
fn run_with_words(exe: &Path, words: [i64; 2]) -> (Option<i32>, String, String) {
    use std::io::Write;
    use std::process::Stdio;
    let mut child = Command::new(exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run artifact");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&bytes)
        .expect("write stdin");
    let got = child.wait_with_output().expect("artifact output");
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    (got.status.code(), text(&got.stdout), text(&got.stderr))
}

/// Each function of std.blas: right counts give 42 (a sum of 0), a count below 0 or with no i64 size 77.
#[test]
fn a_std_blas_count_outside_its_range_reaches_no_memory() {
    let mindc = mindc_bin();
    if !mindc.exists() {
        crate::common::gate::skipped("array_oob_trap_run", "std.blas rows: mindc not found");
        return;
    }
    let kinds = "f32 f32_v l1_f32 l1_f32_v linf_f32 linf_f32_v q16 q16_v l1_q16 l1_q16_v";
    let dots = kinds.split(' ');
    let dots = dots.map(|k| (format!("dot_{k}"), "p, p, n", "4", "0 - 1"));
    let sums = ["f32", "f32_v", "q16_v"].map(|k| format!("matmul_rmajor_{k}"));
    let rows = sums.clone().map(|f| (f, "p, p, q, n, 2", "2", "0 - 1"));
    let cols = sums.clone().map(|f| (f, "p, p, q, 2, n", "2", "0 - 1"));
    // 2^31 rows and columns: each count is right, the product is not.
    let both = sums.map(|f| (f, "p, p, q, n, n", "2", "2147483648"));
    let mut wrong = Vec::new();
    for (i, (name, args, right, bad)) in dots.chain(rows).chain(cols).chain(both).enumerate() {
        let src = format!(
            "import std.blas;\nfn at(n: i64) -> i64 {{\n    {BUF}\n    return {name}({args}) + 42;\n}}\n\
             fn main(argc: i64, argv: i64) -> i64 {{\n    if argv == 0 {{ return 99; }}\n    \
             if argc == 1 {{ return at({right}); }}\n    if argc == 2 {{ return at({bad}); }}\n    \
             return at(4611686018427387904);\n}}\n"
        );
        let got = build_and_run_args(&mindc, &format!("{name}_{i}"), &src, false, 3);
        if got != [42, OOB_CODE, OOB_CODE] {
            wrong.push(format!("{name}({args}): got {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
