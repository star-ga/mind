#![cfg(all(unix, feature = "std-surface", feature = "mlir-lowering"))]
// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! Issue #419: a symbolic tensor dimension must print as `?` in emitted MLIR.
//!
//! `tensor<f32[B,4]>` used to print `tensor<Bx4xf32>`, which the MLIR ranked
//! tensor grammar refuses (`expected non-function type`). The fix is at print
//! time only: shape checking still keys on the symbol names. Static shapes,
//! dynamic-reduction diagnostics and `mlir-opt` acceptance are pinned here.

mod common;
use common::{mindc_bin, scratch_dir};

use std::path::Path;
use std::process::{Command, Output};

fn mindc_emit(tag: &str, src: &str) -> Output {
    let dir = scratch_dir("mlir_symbolic_dim_print");
    let file = dir.join(format!("{tag}.mind"));
    std::fs::write(&file, src).expect("write .mind source");
    Command::new(mindc_bin())
        .arg(&file)
        .arg("--emit-mlir")
        .output()
        .expect("run mindc --emit-mlir")
}

fn emit_ok(tag: &str, src: &str) -> String {
    let out = mindc_emit(tag, src);
    assert!(
        out.status.success(),
        "mindc --emit-mlir failed for {tag}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf8 mlir")
}

const SYM_KEEP: &str = "pub fn keep(t: tensor<f32[B,4]>) -> tensor<f32[B,4]> { return t }\n";

#[test]
fn symbolic_param_result_and_return_print_question_mark() {
    let mlir = emit_ok("sym_keep", SYM_KEEP);
    assert!(
        mlir.contains("func.func @keep(%0: tensor<?x4xf32>) -> tensor<?x4xf32> {"),
        "param and result must print `?` for the symbolic dim:\n{mlir}"
    );
    assert!(
        mlir.contains("return %0 : tensor<?x4xf32>"),
        "return operand type must print `?`:\n{mlir}"
    );
    assert!(
        !mlir.contains("Bx4"),
        "symbol name leaked into MLIR:\n{mlir}"
    );
}

#[test]
fn every_symbolic_position_prints_question_mark() {
    let mlir = emit_ok(
        "sym_two",
        "pub fn keep(t: tensor<f32[B,N]>, u: tensor<f64[3,B]>) -> tensor<f32[B,N]> { return t }\n",
    );
    assert!(
        mlir.contains("@keep(%0: tensor<?x?xf32>, %1: tensor<3x?xf64>) -> tensor<?x?xf32> {"),
        "all symbolic positions (leading, trailing, repeated) print `?`:\n{mlir}"
    );
    assert!(!mlir.contains("tensor<B") && !mlir.contains("xN") && !mlir.contains("xB"));
}

#[test]
fn static_shapes_stay_byte_identical() {
    let mlir = emit_ok(
        "static_keep",
        "pub fn keep(t: tensor<f32[3,4]>) -> tensor<f32[3,4]> { return t }\n",
    );
    let want = "module {\n  func.func @keep(%0: tensor<3x4xf32>) -> tensor<3x4xf32> {\n    \
        return %0 : tensor<3x4xf32>\n  }\n  func.func @main() -> (i64) {\n    \
        %0 = arith.constant 0 : i64\n    return %0 : i64\n  }\n}\n\n";
    assert_eq!(mlir, want, "static shape output changed");
    let rank1 = emit_ok(
        "static_rank1",
        "pub fn keep(t: tensor<i32[8]>) -> tensor<i32[8]> { return t }\n",
    );
    assert!(
        rank1.contains("@keep(%0: tensor<8xi32>) -> tensor<8xi32> {"),
        "{rank1}"
    );
}

#[test]
fn dynamic_reduction_keeps_its_diagnostic() {
    let out = mindc_emit(
        "dyn_sum",
        "pub fn s(t: tensor<f32[B,4]>) -> f32 { return t.sum() }\n",
    );
    assert!(
        !out.status.success(),
        "a dynamic-shape reduction must still be refused"
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("Sum over dynamic-shape tensor (pinned static fold only)"),
        "diagnostic changed: {err}"
    );
}

fn mlir_opt() -> Option<&'static str> {
    ["mlir-opt", "/usr/lib/llvm-20/bin/mlir-opt"]
        .into_iter()
        .find(|bin| Command::new(bin).arg("--version").output().is_ok())
}

fn parses(opt: &str, dir: &Path, name: &str, text: &str) -> Result<(), String> {
    let file = dir.join(name);
    std::fs::write(&file, text).expect("write mlir");
    let out = Command::new(opt).arg(&file).output().expect("run mlir-opt");
    if out.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

#[test]
fn mlir_opt_accepts_the_emitted_text_and_refuses_the_old_text() {
    let Some(opt) = mlir_opt() else {
        common::gate::skipped("mlir_symbolic_dim_print", "mlir-opt not on PATH");
        return;
    };
    let dir = scratch_dir("mlir_symbolic_dim_print_opt");
    let mlir = emit_ok("sym_keep_opt", SYM_KEEP);
    if let Err(e) = parses(opt, &dir, "new.mlir", &mlir) {
        panic!("mlir-opt refused the emitted text: {e}\n{mlir}");
    }
    // Positive control: the pre-fix spelling is refused, so acceptance above is real.
    let old = mlir.replace('?', "B");
    assert_ne!(old, mlir, "control text must differ from the emitted text");
    let err = parses(opt, &dir, "old.mlir", &old).expect_err("mlir-opt must refuse `Bx4`");
    assert!(
        err.contains("expected non-function type"),
        "unexpected refusal: {err}"
    );
}
