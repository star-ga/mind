// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Where the NaN step stands (`src/mlir/canonical_nan.rs`). A value can hide a
//! missing step behind the next one, so this gate reads the emitted text: no
//! float bits are shown or stored without the step, each place of the list is
//! emitted, and a loop over registers has no step. The emitters themselves are
//! counted in tests/canonical_nan_emitters.rs.

#![cfg(all(
    unix,
    feature = "mlir-build",
    feature = "std-surface",
    feature = "cross-module-imports"
))]

mod common;
#[path = "support/nan_corpus.rs"]
mod nan_corpus;
#[path = "support/nan_text.rs"]
mod nan_text;
#[path = "support/nan_vector.rs"]
mod nan_vector;

use libmind::mlir::{Unit, lower_ir_to_mlir, lower_ir_to_mlir_with_entry};
use nan_corpus::Form;
use nan_text::check;
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;

fn mlir_of(name: &str, text: &str) -> String {
    let dir = common::scratch_dir("canonical_nan_places");
    let path = dir.join(format!("{name}.mind"));
    std::fs::write(&path, text).expect("write program");
    let out = Command::new(common::mindc_bin())
        .args([path.to_str().unwrap(), "--emit-mlir"])
        .output()
        .expect("spawn mindc");
    let mlir = String::from_utf8(out.stdout).expect("MLIR text");
    assert!(
        out.status.success() && mlir.contains("func.func"),
        "{name}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    mlir
}

/// `bits` through a step on f32 bits with the infinity `inf` and the operation `last`.
fn step32(inf: u32, last: &str) -> String {
    format!(
        "%b = arith.bitcast %x : f32 to i32\n%m = arith.constant 2147483647 : i32\n\
         %i = arith.constant {inf} : i32\n%q = arith.constant 2143289344 : i32\n\
         %a = arith.andi %b, %m : i32\n%c = arith.cmpi ugt, %a, %i : i32\n\
         %r = {last} : i32\nllvm.store %r, %p : i32, !llvm.ptr"
    )
}

#[test]
fn the_check_of_the_text_can_fail() {
    let select = "arith.select %c, %q, %b";
    let good = step32(0x7F80_0000, select);
    assert!(check(&good, &mut BTreeMap::new()).is_empty(), "{good}");
    for fault in [
        "%1 = arith.divf %0, %0 : f64\n%2 = arith.bitcast %1 : f64 to i64",
        "%2 = arith.bitcast %1 : i64 to f64",
        "%2 = arith.extf %1 : f32 to f64",
        "llvm.store %1, %2 : f32, !llvm.ptr",
        "llvm.store %1, %2 : vector<8xf32>, !llvm.ptr",
        "%1 = arith.sqrt %0 : f64\n%3 = tensor.insert %1 into %2[%i] : tensor<2xf64>",
        "%1 = arith.sqrt %0 : f64\nllvm.call @f(%1, %5) : (f64, i64) -> ()",
        "%1 = llvm.call @f(%0) : (i64) -> f64",
        "%1 = arith.subf %0, %0 : f64\nlinalg.yield %1 : f64",
        "%2 = linalg.fill ins(%1 : f64) outs(%0 : tensor<2xf64>) -> tensor<2xf64>",
        "%1 = arith.divf %0, %0 : f64\nreturn %4, %1 : i64, f64",
        "return %0 : tensor<2xf64>",
        "%1 = arith.constant 0x7FF8000000000001 : f64\nreturn %1 : f64",
        // The part of a sum is a register; its caller and every other function are looked at.
        "llvm.func internal @__mind_f32_dot_sum(%a: !llvm.ptr) -> f32 {\nllvm.return %1 : f32\n}\n\
         func.func @f() {\n%1 = llvm.call @__mind_f32_dot_sum(%0) : (!llvm.ptr) -> f32",
        "llvm.func internal @__mind_f32_dot_other(%a: !llvm.ptr) {\nllvm.store %1, %a : f32, !llvm.ptr",
        // A step in name only, an infinity that is one too high, raw bits beside the step.
        &step32(0x7F80_0000, "arith.ori %b, %b"),
        &step32(0x7F80_0001, select),
        &format!("{good}\nllvm.store %b, %p : i32, !llvm.ptr"),
    ] {
        assert_eq!(check(fault, &mut BTreeMap::new()).len(), 1, "{fault}");
    }
    // An array: the value itself, or a new one when an element changes.
    let good = mlir_of("itself", "pub fn itself(a: [f32; 2]) -> [f32; 2] { a }\n");
    assert!(check(&good, &mut BTreeMap::new()).is_empty(), "{good}");
    for (part, other) in [
        ("arith.cmpi ne", "arith.cmpi eq"),
        ("tensor.yield %nany_nanret0", "tensor.yield %nanel_nanret0"),
        ("scf.yield %nano_nanret0", "scf.yield %0"),
    ] {
        assert!(good.contains(part), "{good}");
        let fault = good.replace(part, other);
        assert!(!check(&fault, &mut BTreeMap::new()).is_empty(), "{fault}");
    }
}

const LIBRARY: &str = "
pub fn early(a: f64) -> f64 { if a > 1.0 { return a; } a * a }
pub fn half(a: f64) -> f32 { return a as f32; }
pub fn narrowed(a: f64) -> f32 { return a; }
";

/// Two branches bind one name with different types, so a merge column carries both.
const MERGE: &str = "
fn pick(c: i64, x: f64) -> i64 {
    if c > 0 { let v: f64 = x * 2.0; } else { let v: i64 = c + 1; }
    c
}
fn pick32(c: i64, x: f32) -> i64 {
    if c > 0 { let v: f32 = x * x; } else { let v: i64 = c + 1; }
    c
}
fn main() -> i64 { pick(1, 2.0) + pick32(1, 2.0 as f32) }
";

/// Arrays of floats that a host gives and gets.
const ARRAYS: &str = "
pub fn less(a: [f64; 2], b: [f64; 1]) -> [f64; 2] { a - b }
pub fn less32(a: [f32; 2], b: [f32; 1]) -> [f32; 2] { a - b }
pub fn itself(a: [f64; 2]) -> [f64; 2] { a }
pub fn more(a: [f64; 2], b: [f64; 2]) -> [f64; 2] { a * b / a + b }
fn main() -> i64 { 0 }
";

/// Arrays of floats have arithmetic; they have no order and no equality.
#[test]
fn arrays_of_floats_are_not_compared() {
    for symbol in ["==", "!=", "<"] {
        let text = format!(
            "pub fn f(a: [f64; 2], b: [f64; 2]) -> bool {{ a {symbol} b }}\nfn main() -> i64 {{ 0 }}\n"
        );
        let refused = libmind::compile_source(&text, &libmind::CompileOptions::default());
        let report = format!("{:?}", refused.err().expect(symbol));
        assert!(report.contains("E2005"), "{symbol}: {report}");
    }
}

/// The result of an operator of two arrays is an array, at once and under a name.
#[test]
fn the_result_of_array_arithmetic_is_an_array() {
    for body in ["a * b / a + b", "a - (b + a)", "let c = a * b; c - a"] {
        let text = format!(
            "pub fn f(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {{ {body} }}\nfn main() -> i64 {{ 0 }}\n"
        );
        let made = libmind::compile_source(&text, &libmind::CompileOptions::default());
        assert!(made.is_ok(), "{body}: {:?}", made.err());
    }
}

/// A tensor is filled only with a constant: arithmetic of a tensor and a scalar has no lowering.
const FILLS: &str = "
pub fn filled() -> tensor<f64[2]> { let t: tensor<f64[2]> = 1.5; t }
pub fn filled32() -> tensor<f32[2]> { let t: tensor<f32[2]> = -1.5; t }
";

/// A module without functions: the host reads the values of its entry.
const ENTRY: &str = "let a: f64 = 0.0;\na / a\n";

#[test]
fn no_float_bits_leave_without_the_step() {
    let vector = nan_vector::module();
    let mut texts = vec![
        mlir_of("library", LIBRARY),
        mlir_of("merge", MERGE),
        lower_ir_to_mlir(&vector).expect("lower").text,
        mlir_of("arrays", ARRAYS),
        mlir_of("fills", FILLS),
        mlir_of("entry", ENTRY),
        // A `main` beside the functions changes nothing for the host.
        mlir_of("both", &format!("{LIBRARY}fn main() -> i64 {{ 0 }}\n")),
    ];
    for form in [Form::RunTime, Form::Literal] {
        for (i, (text, _)) in nan_corpus::programs(form).iter().enumerate() {
            texts.push(mlir_of(&format!("{form:?}{i}"), text));
        }
    }
    let mut seen = BTreeMap::new();
    let mut tags = BTreeSet::new();
    let mut faults = Vec::new();
    for text in &texts {
        faults.extend(check(text, &mut seen));
        tags.extend(
            text.split("%nanc_")
                .skip(1)
                .filter_map(|t| t.split('_').next()),
        );
    }
    assert!(
        faults.is_empty(),
        "{} without the step:\n{}",
        faults.len(),
        faults.join("\n")
    );
    let kinds = [
        "array result",
        "array store",
        "bits to float",
        "external argument",
        "external result",
        "float to bits",
        "result",
        "same type",
        "store",
        "tensor element",
        "tensor fill",
        "width",
    ];
    assert_eq!(
        seen.keys().copied().collect::<Vec<_>>(),
        kinds,
        "nothing was compared for a kind"
    );
    // The list of the emitter: each place stands in some emitted text.
    let list = concat!(env!("CARGO_MANIFEST_DIR"), "/src/mlir/canonical_nan.rs");
    let list = std::fs::read_to_string(list).expect("the list of places");
    let named: BTreeSet<&str> = list
        .lines()
        .filter_map(|l| l.trim().strip_prefix("Place::")?.split_once("=> \""))
        .map(|(_, tag)| tag.trim_end_matches("\","))
        .collect();
    assert!(named.len() >= 11, "{named:?}");
    assert_eq!(tags, named, "a place without an emitted step");
    assert!(
        texts[2].contains("arith.constant 0x7FF8000000000000 : f64"),
        "{}",
        texts[2]
    );
}

/// The text of the entry module of an executable: nothing outside calls its functions.
fn executable(source: &str) -> String {
    let ir = libmind::compile_source(source, &libmind::CompileOptions::default());
    lower_ir_to_mlir_with_entry(&ir.expect("compile").ir, Unit::Executable)
        .expect("lower")
        .text
}

#[test]
fn a_loop_over_registers_has_no_step_and_a_kernel_has_one() {
    let source = "fn sum(a: f64, b: f64, n: i64) -> f64 {
    let mut s: f64 = 0.0;
    let mut i: i64 = 0;
    while i < n { s = s + a * b; i = i + 1; }
    s
}
fn main() -> i64 { __mind_f64_to_bits(sum(1.5, 2.0, 9)) }
";
    let text = executable(source);
    let sum = text
        .split("func.func @sum")
        .nth(1)
        .and_then(|t| t.split("func.func").next())
        .expect("sum");
    assert!(
        sum.contains("arith.mulf") && sum.contains("^while_body"),
        "{sum}"
    );
    assert!(!sum.contains("%nan"), "{sum}");
    assert_eq!(text.matches("= arith.select %nanc_").count(), 1, "{text}");
    // In a library the result of `sum` has the step, behind the loop.
    let text = mlir_of("loops", source);
    let (_, sum) = text.split_once("^while_after").expect("loop");
    assert_eq!(
        sum.matches("= arith.select %nanc_hostret").count(),
        1,
        "{sum}"
    );
    assert_eq!(text.matches("= arith.select %nanc_").count(), 2, "{text}");
    for (kernel, args) in [
        ("dot_f32_v", "p, p, 9"),
        ("dot_l1_f32_v", "p, p, 9"),
        ("dot_linf_f32_v", "p, p, 9"),
        ("matmul_rmajor_f32_v", "p, p, p, 1, 9"),
    ] {
        let program = format!(
            "fn main() -> i64 {{ let p: i64 = __mind_alloc(64); __mind_blas_{kernel}({args}) }}\n"
        );
        let text = mlir_of(kernel, &program);
        assert_eq!(
            text.matches("= arith.select %nanc_").count(),
            1,
            "{kernel}: {text}"
        );
        // Behind the last operation on floats of the row or of the vector. The f32
        // sums are functions behind the program: their caller takes the step.
        let text = text.split("llvm.func internal @__mind_f32_").next();
        let text = text.expect("the program");
        let step = text.find("%nanb_").expect("step");
        let last = ["llvm.call @__mind_f32_", "arith.maximumf"]
            .iter()
            .filter_map(|op| text.rfind(op))
            .max()
            .expect("kernel");
        assert!(step > last, "{kernel}: a step inside of the loop\n{text}");
    }
}
