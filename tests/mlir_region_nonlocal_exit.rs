// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `return`, `break` or `continue` that leaves a `region` body must close
//! every region frame it leaves.
//!
//! The MLIR lowering emitted `__mind_region_exit` only after the region body
//! fell through. A non-local exit out of the body skipped it, so the frame and
//! its tracked allocations stayed open, and the runtime frame stack (64 deep)
//! aborted the process after 64 such exits.
//!
//! The structural test counts the exit calls in the emitted MLIR text. The run
//! test builds each program and calls it more than 64 times per process. Since
//! a return frees the frame, a return of a region allocation must not compile.

#![cfg(all(
    feature = "std-surface",
    any(feature = "mlir-lowering", feature = "mlir-build")
))]

mod common;

/// Calls `f(5)` 100 times: more than the 64 frames of the runtime stack.
const DRIVER: &str = "pub fn drive() -> i64 {\n    let mut k: i64 = 0;\n    let mut t: i64 = 0;\n    while k < 100 {\n        t = t + f(5);\n        k = k + 1;\n    }\n    return t;\n}\n";

/// (name, source of `f`, `__mind_region_exit` calls in the MLIR, `drive()`).
const CASES: &[(&str, &str, usize, i64)] = &[
    (
        "return from an if inside a region",
        "pub fn f(n: i64) -> i64 {\n    let r = region {\n        let m = __mind_alloc(16);\n        if n >= 0 {\n            return n + 1;\n        }\n        0\n    };\n    return r;\n}\n",
        2,
        600,
    ),
    (
        "return from two nested regions",
        "pub fn f(n: i64) -> i64 {\n    let r = region {\n        let a = __mind_alloc(16);\n        let q = region {\n            let b = __mind_alloc(16);\n            if n >= 0 {\n                return n + 2;\n            }\n            0\n        };\n        q\n    };\n    return r;\n}\n",
        4,
        700,
    ),
    (
        "break out of a region in a loop body",
        "pub fn f(n: i64) -> i64 {\n    let mut i: i64 = 0;\n    let mut s: i64 = 0;\n    while i < n {\n        i = i + 1;\n        region {\n            let m = __mind_alloc(16);\n            if i == 3 {\n                break;\n            }\n        }\n        s = s + i;\n    }\n    return s;\n}\n",
        2,
        300,
    ),
    (
        "continue out of a region in a loop body",
        "pub fn f(n: i64) -> i64 {\n    let mut i: i64 = 0;\n    let mut s: i64 = 0;\n    while i < n {\n        i = i + 1;\n        region {\n            let m = __mind_alloc(16);\n            if i == 3 {\n                continue;\n            }\n        }\n        s = s + i;\n    }\n    return s;\n}\n",
        2,
        1200,
    ),
    (
        // Control: a break that stays inside the region closes no frame.
        "break of a loop inside a region",
        "pub fn f(n: i64) -> i64 {\n    let r = region {\n        let a = __mind_alloc(16);\n        let mut i: i64 = 0;\n        while i < n {\n            i = i + 1;\n            if i == 2 {\n                break;\n            }\n        }\n        i\n    };\n    return r;\n}\n",
        1,
        200,
    ),
    (
        // The region body ends in the return, so the body closes the frame and
        // the region emits no fall-through exit. Nothing runs after it.
        "a region body that ends in a return",
        "pub fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        return n + 3;\n    }\n    return 0;\n}\n",
        1,
        800,
    ),
    (
        "a region body that ends in a break",
        "pub fn f(n: i64) -> i64 {\n    let mut i: i64 = 0;\n    let mut s: i64 = 0;\n    while i < n {\n        i = i + 1;\n        s = s + i;\n        region {\n            let m = __mind_alloc(16);\n            break;\n        }\n    }\n    return s;\n}\n",
        1,
        100,
    ),
    (
        "a region body that ends in a continue",
        "pub fn f(n: i64) -> i64 {\n    let mut i: i64 = 0;\n    let mut s: i64 = 0;\n    while i < n {\n        i = i + 1;\n        s = s + i;\n        region {\n            let m = __mind_alloc(16);\n            continue;\n        }\n    }\n    return s;\n}\n",
        1,
        1500,
    ),
    (
        // One exit per branch, and the fall-through exit in the join block
        // that no branch reaches.
        "a return in both branches of an if in a region",
        "pub fn f(n: i64) -> i64 {\n    region {\n        let m = __mind_alloc(16);\n        if n >= 0 {\n            return n + 4;\n        } else {\n            return n - 4;\n        }\n    }\n    return 0;\n}\n",
        3,
        900,
    ),
    (
        "a return from a loop inside a region",
        "pub fn f(n: i64) -> i64 {\n    let r = region {\n        let a = __mind_alloc(16);\n        let mut i: i64 = 0;\n        while i < n {\n            i = i + 1;\n            if i == 3 {\n                return i + 10;\n            }\n        }\n        i\n    };\n    return r;\n}\n",
        2,
        1300,
    ),
];

/// Returns a region allocation out of the region. The return closes the frame
/// first, so the caller would get freed memory: the compiler must refuse it.
const ESCAPE: &str = "pub fn f(n: i64) -> i64 {\n    let r = region {\n        let m = __mind_alloc(16);\n        if n >= 0 {\n            return m;\n        }\n        0\n    };\n    return r;\n}\n";

fn lower(src: &str) -> String {
    let module = libmind::parser::parse(src).unwrap_or_else(|e| panic!("parse: {e:?}"));
    let ir = libmind::eval::lower::lower_to_ir(&module).expect("lower to IR");
    libmind::mlir::lower_ir_to_mlir(&ir)
        .expect("lower to MLIR")
        .text
}

fn exit_calls(text: &str) -> usize {
    text.lines()
        .filter(|l| l.contains("call @__mind_region_exit("))
        .count()
}

#[test]
fn every_exit_path_out_of_a_region_closes_its_frames() {
    for (name, src, want, _) in CASES {
        let text = lower(src);
        assert_eq!(
            exit_calls(&text),
            *want,
            "{name}: wrong number of region exit calls:\n{text}"
        );
    }
}

#[test]
fn a_return_out_of_a_region_closes_the_frame_first() {
    let text = lower(CASES[0].1);
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let ret = lines
        .iter()
        .position(|l| l.starts_with("return %") && l.contains(": i64"))
        .expect("a return in f");
    assert!(
        lines[..ret]
            .iter()
            .rev()
            .take_while(|l| !l.starts_with('^'))
            .any(|l| l.contains("call @__mind_region_exit(")),
        "the first return of f must follow a region exit in its block:\n{text}"
    );
}

#[test]
fn no_op_follows_a_terminator_in_its_block() {
    // mlir-opt rejects an op after a block terminator. A fall-through region
    // exit after the return that left the region, or a statement lowered
    // after a region that always leaves, is that shape.
    const TERMINATORS: [&str; 4] = ["return", "llvm.return", "cf.br ", "cf.cond_br "];
    for (name, src, _, _) in CASES {
        let text = lower(src);
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("//"))
            .collect();
        for pair in lines.windows(2) {
            if TERMINATORS.iter().any(|t| pair[0].starts_with(t)) {
                assert!(
                    pair[1].starts_with('^') || pair[1].starts_with('}'),
                    "{name}: `{}` follows the terminator `{}`:\n{text}",
                    pair[1],
                    pair[0]
                );
            }
        }
    }
}

#[test]
fn mindc_refuses_a_return_of_a_region_allocation() {
    let dir = common::scratch_dir("mlir_region_nonlocal_exit_escape");
    let src_path = dir.join("escape.mind");
    std::fs::write(&src_path, ESCAPE).expect("write source");
    let out = std::process::Command::new(common::mindc_bin())
        .arg(&src_path)
        .arg("--emit-mlir")
        .output()
        .expect("run mindc");
    let said = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !out.status.success() && said.contains("safety::region_escape"),
        "mindc must refuse the return of a region allocation (status {:?}):\n{said}",
        out.status
    );
}

#[test]
fn no_ssa_value_is_defined_twice() {
    // Nested regions with an allocation each used to name both track results
    // from the sum of three ids, and two sums could be equal.
    for (name, src, _, _) in CASES {
        let text = lower(src);
        let mut seen = std::collections::BTreeSet::new();
        for line in text.lines().map(str::trim) {
            if line.starts_with("func.func") {
                seen.clear();
            }
            let Some((lhs, _)) = line.split_once(" = ") else {
                continue;
            };
            if lhs.starts_with('%') {
                assert!(
                    seen.insert(lhs.to_string()),
                    "{name}: {lhs} defined twice:\n{text}"
                );
            }
        }
    }
}

#[cfg(all(unix, feature = "mlir-build", feature = "cross-module-imports"))]
#[test]
fn non_local_exits_out_of_regions_run_past_the_frame_limit() {
    use std::process::Command;

    let dir = common::scratch_dir("mlir_region_nonlocal_exit");
    for (i, (name, src, _, expected)) in CASES.iter().enumerate() {
        let src_path = dir.join(format!("case{i}.mind"));
        let so = dir.join(format!("case{i}.so"));
        std::fs::write(&src_path, format!("{src}\n{DRIVER}")).expect("write source");
        let out = Command::new(common::mindc_bin())
            .arg(&src_path)
            .arg("--emit-shared")
            .arg(&so)
            .output()
            .expect("run mindc");
        if !common::gate::compiled("mlir_region_nonlocal_exit", &out) {
            return;
        }
        let py = format!(
            "import ctypes\n\
             d = ctypes.CDLL(r'{}').drive\n\
             d.restype = ctypes.c_int64\n\
             d.argtypes = []\n\
             print(d())\n",
            so.to_string_lossy()
        );
        let run = Command::new("python3")
            .args(["-c", &py])
            .output()
            .expect("python3");
        let got = String::from_utf8_lossy(&run.stdout).trim().to_string();
        assert_eq!(
            got,
            expected.to_string(),
            "{name}: drive() returned {got:?} (status {:?}); stderr: {}",
            run.status,
            String::from_utf8_lossy(&run.stderr)
        );
    }
}
