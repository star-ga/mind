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
        mlir.lines()
            .any(|l| l.trim().starts_with("return %") && l.ends_with(" : tensor<?x4xf32>")),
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
    // Integers: a result of floats takes the NaN step, one line for each operation.
    let mlir = emit_ok(
        "static_keep",
        "pub fn keep(t: tensor<i32[3,4]>) -> tensor<i32[3,4]> { return t }\n",
    );
    let want = "module {\n  func.func @keep(%0: tensor<3x4xi32>) -> tensor<3x4xi32> {\n    \
        return %0 : tensor<3x4xi32>\n  }\n  func.func @main() -> (i64) {\n    \
        %0 = arith.constant 0 : i64\n    return %0 : i64\n  }\n}\n\n";
    assert_eq!(mlir, want, "static shape output changed");
    let float = emit_ok(
        "static_float",
        "pub fn keep(t: tensor<f32[3,4]>) -> tensor<f32[3,4]> { return t }\n",
    );
    assert!(
        float.contains("@keep(%0: tensor<3x4xf32>) -> tensor<3x4xf32> {") && !float.contains('?'),
        "{float}"
    );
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

/// Each op that allocates its result prints the size operand of a symbolic dimension: mlir-opt
/// refuses `tensor.empty() : tensor<?xf32>` ("incorrect number of dynamic sizes").
#[test]
fn mlir_opt_accepts_every_op_on_a_symbolic_shape() {
    let rows = [
        (
            "relu",
            "(t: tensor<f32[B]>) -> tensor<f32[B]> { return tensor.relu(t) }",
            1,
        ),
        (
            "relu2",
            "(t: tensor<f32[B,4]>) -> tensor<f32[B,4]> { return tensor.relu(t) }",
            1,
        ),
        (
            "matmul",
            "(a: tensor<f32[B,4]>, b: tensor<f32[4,N]>) -> tensor<f32[B,N]> { return tensor.matmul(a, b) }",
            2,
        ),
        (
            "rows",
            "(a: tensor<f32[B,4]>, b: tensor<f32[4,2]>) -> tensor<f32[B,2]> { return a @ b }",
            1,
        ),
        (
            "cols",
            "(a: tensor<f32[3,4]>, b: tensor<f32[4,N]>) -> tensor<f32[3,N]> { return a @ b }",
            1,
        ),
        (
            "add",
            "(a: tensor<f32[B,4]>, b: tensor<f32[B,4]>) -> tensor<f32[B,4]> { return a + b }",
            0,
        ),
    ];
    let opt = mlir_opt();
    if opt.is_none() {
        common::gate::skipped("mlir_symbolic_dim_print", "mlir-opt not on PATH");
    }
    let dir = scratch_dir("mlir_symbolic_dim_ops");
    for (name, body, sizes) in rows {
        let mlir = emit_ok(name, &format!("pub fn f{body}\n"));
        // The sizes that the operation needs; the NaN step (`%nan..`) reads its own.
        let dims = mlir.lines().filter(|l| l.contains("= tensor.dim %"));
        let (step, op): (Vec<_>, Vec<_>) = dims.partition(|l| l.trim().starts_with("%nan"));
        assert_eq!(op.len(), sizes, "{name}:\n{mlir}");
        assert!(!step.is_empty(), "{name}:\n{mlir}");
        if let Some(Err(e)) = opt.map(|opt| parses(opt, &dir, &format!("{name}.mlir"), &mlir)) {
            panic!("{name}: mlir-opt refused the text: {e}\n{mlir}");
        }
    }
    // The columns of `a @ b` come from `b`, also when both sides have a symbolic dimension.
    let mlir = emit_ok("both", &format!("pub fn f{}\n", rows[2].1));
    assert!(mlir.contains("= tensor.dim %0, %tmp2_d0_axis"), "{mlir}");
    assert!(mlir.contains("= tensor.dim %1, %tmp2_d1_axis"), "{mlir}");
}

/// The exporter of the evaluator (`eval::to_mlir`): it printed the symbol name as a size and as
/// the bound of the gather loop.
#[test]
fn the_exporter_prints_sizes_for_slice_gather_and_relu() {
    use libmind::ir::{IRModule, Instr, SliceSpec, ValueId};
    use libmind::types::{DType, ShapeDim};
    let slice = |axis, start, end, stride| {
        let dims = vec![SliceSpec {
            axis,
            start,
            end,
            stride,
        }];
        Instr::Slice {
            dst: ValueId(2),
            src: ValueId(0),
            dims,
        }
    };
    let gather = |axis| Instr::Gather {
        dst: ValueId(2),
        src: ValueId(0),
        indices: ValueId(1),
        axis,
    };
    let rows = [
        ("slice_other_axis", slice(1, 0, Some(2), 1)),
        ("slice_known_end", slice(0, 1, Some(3), 1)),
        ("slice_to_the_end", slice(0, 1, None, 2)),
        ("slice_strided", slice(1, 0, Some(4), 3)),
        ("slice_from", slice(1, 1, None, 1)),
        ("gather_rows", gather(0)),
        ("gather_columns", gather(1)),
        (
            "relu",
            Instr::Relu {
                dst: ValueId(2),
                src: ValueId(0),
            },
        ),
    ];
    let opt = mlir_opt();
    let dir = scratch_dir("mlir_symbolic_dim_exporter");
    for (name, op) in rows {
        for (kind, dim) in [("sym", ShapeDim::Sym("B")), ("static", ShapeDim::Known(5))] {
            let mut ir = IRModule::new();
            let shape = vec![dim.clone(), ShapeDim::Known(4)];
            let fill = Some(0.0);
            ir.instrs
                .push(Instr::ConstTensor(ValueId(0), DType::F32, shape, fill));
            ir.instrs
                .push(Instr::ConstTensor(ValueId(1), DType::I32, vec![dim], fill));
            ir.instrs.push(op.clone());
            let text = libmind::eval::to_mlir(&ir, "main");
            // A constant of a symbolic shape has no operand with its size: the test gives one.
            let text = text
                .replace("tensor.empty() : tensor<?", "tensor.empty(%n) : tensor<?")
                .replacen(
                    "() -> () {\n",
                    "() -> () {\n    %n = arith.constant 5 : index\n",
                    1,
                );
            assert!(
                !text.contains("[B") && !text.contains(" B"),
                "{name}: {text}"
            );
            if let Some(Err(e)) =
                opt.map(|opt| parses(opt, &dir, &format!("{name}_{kind}.mlir"), &text))
            {
                panic!("{name} {kind}: mlir-opt refused the text: {e}\n{text}");
            }
        }
    }
}

/// The size operand of a symbolic dimension reads that dimension and no other: 0, then 1.
#[test]
fn a_size_operand_reads_its_own_axis() {
    let mlir = emit_ok(
        "sym_axis",
        "fn f(a: tensor<f32[N,M]>) -> tensor<f32[N,M]> { return tensor.relu(a) }\n",
    );
    for axis in 0..2 {
        let constant = format!("_d{axis}_axis = arith.constant {axis} : index");
        assert!(mlir.contains(&constant), "{constant}\n{mlir}");
        let read = format!("_d{axis} = tensor.dim %0, %");
        assert!(mlir.contains(&read), "{read}\n{mlir}");
    }
    assert!(!mlir.contains("arith.constant 2 : index"), "{mlir}");
}
