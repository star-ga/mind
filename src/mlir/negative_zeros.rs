// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A float table of which each element is `-0.0` keeps the sign.
//!
//! `mlir-translate` takes a constant array of equal elements for a zero array when the element
//! compares equal to zero, and `-0.0` does: it writes `zeroinitializer`, so `[-0.0, -0.0]` was
//! read as `+0.0`. One other element beside it gives the right table. So the native build writes
//! such a tensor as a loop that stores the element. It does so in the folded text, where the
//! constants stand that folding made (see [`crate::mlir::const_globals`]). `--emit-mlir` shows the
//! constant.

use std::borrow::Cow;
use std::fmt::Write;

/// How `mlir-opt` prints a tensor constant of which each element is `-0.0`.
const TABLE: &str = " = arith.constant dense<-0.000000e+00> : tensor<";

/// `mlir` with a `tensor.generate` in the place of each table of `-0.0`.
pub(super) fn write_out(mlir: &str) -> Cow<'_, str> {
    if !mlir.contains(TABLE) {
        return Cow::Borrowed(mlir);
    }
    let mut out = String::with_capacity(mlir.len() + 256);
    for (at, line) in mlir.split_inclusive('\n').enumerate() {
        match generated(line, at) {
            Some(text) => out.push_str(&text),
            None => out.push_str(line),
        }
    }
    Cow::Owned(out)
}

/// The loop for the constant on `line`, the line `at`; `None` for every other line, and for a
/// tensor without a fixed shape.
fn generated(line: &str, at: usize) -> Option<String> {
    let (name, rest) = line.split_once(TABLE)?;
    let (shape, end) = rest.split_once('>')?;
    let mut parts: Vec<&str> = shape.split('x').collect();
    let element = parts.pop()?;
    if !parts.iter().all(|size| size.parse::<u64>().is_ok()) {
        return None;
    }
    let indices: Vec<String> = (0..parts.len())
        .map(|axis| format!("%nz{at}_{axis}: index"))
        .collect();
    let mut text = format!("{name} = tensor.generate {{\n");
    let _ = writeln!(text, "    ^bb0({}):", indices.join(", "));
    let _ = writeln!(text, "    %nz{at} = arith.constant -0.0 : {element}");
    let _ = writeln!(text, "    tensor.yield %nz{at} : {element}");
    let _ = write!(text, "    }} : tensor<{shape}>{end}");
    Some(text)
}

#[cfg(test)]
mod tests {
    use super::write_out;

    #[test]
    fn a_table_of_negative_zeros_is_a_loop() {
        let line = "    %cst = arith.constant dense<-0.000000e+00> : tensor<2x3xf32> loc(#loc1)\n";
        let want = "    %cst = tensor.generate {
    ^bb0(%nz0_0: index, %nz0_1: index):
    %nz0 = arith.constant -0.0 : f32
    tensor.yield %nz0 : f32
    } : tensor<2x3xf32> loc(#loc1)\n";
        assert_eq!(write_out(line), want);
    }

    #[test]
    fn every_other_constant_stays() {
        for text in [
            "    %cst = arith.constant dense<0.000000e+00> : tensor<2xf64>\n",
            "    %cst = arith.constant dense<[-0.000000e+00, 1.000000e+00]> : tensor<2xf64>\n",
            "    %cst = arith.constant dense<-0.000000e+00> : vector<2xf64>\n",
            "    %cst = arith.constant -0.000000e+00 : f64\n",
        ] {
            assert_eq!(write_out(text), text);
        }
    }
}
