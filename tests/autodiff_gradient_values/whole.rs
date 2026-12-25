// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! An index or a slice that reads every element passes its gradient to the
//! source. One that reads a part is refused.

use super::dense::{Values, run};
use super::harness::{check_source, differentiated, refusal};
use libmind::differentiate_function;
use libmind::ir::{IRModule, IndexSpec, Instr, SliceSpec, ValueId};
use libmind::types::{DType, ShapeDim};

const V: &str = "let v: tensor<f32[3]> = 1;\n";
const X: &str = "let x: tensor<f32[2,3]> = 1;\n";
const C: &str = "let c: tensor<f32[2,3,4]> = 1;\n";

fn slice(of: &str, axis: i64, start: i64, end: i64) -> String {
    format!("tensor.slice({of}, axis={axis}, start={start}, end={end})")
}

fn stride(of: &str, axis: i64, start: i64, end: i64, step: i64) -> String {
    format!("tensor.slice_stride({of}, axis={axis}, start={start}, end={end}, step={step})")
}

#[test]
fn a_slice_of_a_whole_axis_passes_the_gradient() {
    let axes: [(&str, &str, i64, i64); 9] = [
        (V, "v", 0, 3),
        (V, "v", -1, 3),
        (X, "x", 0, 2),
        (X, "x", 1, 3),
        (X, "x", -1, 3),
        (X, "x", -2, 2),
        (C, "c", 1, 3),
        (C, "c", 2, 4),
        (C, "c", -1, 4),
    ];
    for (lets, name, axis, len) in axes {
        let part = slice(name, axis, 0, len);
        check_source(&format!("{lets}tensor.sum({part} * {name})\n"));
        let part = stride(name, axis, 0, len, 1);
        check_source(&format!("{lets}tensor.sum({part} * {name})\n"));
    }
    let chain = slice(&slice("x", 0, 0, 2), 1, 0, 3);
    check_source(&format!("{X}tensor.sum({chain} * x)\n"));
    let squared = slice("x * x", 1, 0, 3);
    let doubles = "let x: tensor<f64[2,3]> = 1;\n";
    check_source(&format!("{doubles}tensor.sum({squared})\n"));
    let whole = slice("x", 0, 0, 2);
    let y = "let y: tensor<f32[3]> = 2;\n";
    check_source(&format!(
        "{X}{y}tensor.sum(tensor.mean({whole}, axes=[0]) * y)\n"
    ));
    check_source(&format!("{X}tensor.mean({})\n", slice("x", 1, 0, 3)));
    let w = "let w: tensor<f32[3,2]> = 2;\n";
    let left = slice("x", 1, 0, 3);
    check_source(&format!("{X}{w}tensor.sum(tensor.matmul({left}, w))\n"));
}

/// The shape of the gradient of the one input.
fn gradient_shape(source: &str) -> Vec<usize> {
    let (_, result) = differentiated(source);
    let grad = result.gradients.values().next().expect("a gradient");
    run(&result.gradient_module, &Values::new())[grad]
        .dims
        .clone()
}

#[test]
fn an_empty_axis_and_a_length_beside_a_symbol() {
    let empty = "let x: tensor<f32[0,3]> = 1;\n";
    let all = slice("x", 0, 0, 0);
    assert_eq!(
        gradient_shape(&format!("{empty}tensor.sum({all})\n")),
        [0, 3]
    );
    // The sliced axis has a number; the other one does not need it.
    let open = "let x: tensor<f32[2,N]> = 1;\n";
    let (_, result) = differentiated(&format!("{open}tensor.sum({})\n", slice("x", 0, 0, 2)));
    assert_eq!(result.gradients.len(), 1);
}

#[test]
fn an_index_into_an_axis_of_length_one_gives_the_gradient_the_shape_of_the_source() {
    let programs: [(&str, &str, i64); 6] = [
        ("x: tensor<f32[1,3]>", "y: tensor<f32[3]>", 0),
        ("x: tensor<f32[3,1]>", "y: tensor<f32[3]>", 1),
        ("x: tensor<f64[3,1]>", "y: tensor<f64[3]>", -1),
        ("x: tensor<f32[1,3]>", "y: tensor<f32[3]>", -2),
        ("x: tensor<f32[2,1,4]>", "y: tensor<f32[2,4]>", 1),
        ("x: tensor<f32[1]>", "y: tensor<f32[3]>", 0),
    ];
    for (x, y, axis) in programs {
        let one = format!("tensor.index(x, axis={axis}, i=0)");
        check_source(&format!(
            "let {x} = 1;\nlet {y} = 2;\ntensor.sum({one} * y)\n"
        ));
    }
    let row = "let x: tensor<f32[1,3]> = 1;\ntensor.sum(tensor.index(x, axis=0, i=0))\n";
    assert_eq!(gradient_shape(row), [1, 3]);
}

#[test]
fn an_index_or_a_slice_of_a_part_is_refused() {
    let open = "let x: tensor<f32[N,3]> = 1;\n";
    let row = "let x: tensor<f32[1,3]> = 1;\n";
    let parts = [
        (V, slice("v", 0, 0, 2)),
        (V, slice("v", 0, 1, 3)),
        (V, slice("v", 0, 0, 0)),
        (X, slice("x", 0, 0, 1)),
        (X, slice("x", 1, 0, 2)),
        // The last axis has 3 elements, the first one 2.
        (X, slice("x", -1, 0, 2)),
        (C, slice("c", 2, 0, 3)),
        (C, slice("c", -1, 0, 2)),
        (C, stride("c", -1, 0, 2, 1)),
        (X, stride("x", 1, 0, 3, 2)),
        (X, stride("x", 1, 0, 3, -1)),
        (X, stride("x", 1, 2, 0, -1)),
        (X, stride("x", 1, -1, 3, 1)),
        (X, stride("x", 1, 0, -1, 1)),
        (X, stride("x", 1, 0, 5, 1)),
        (open, slice("x", 0, 0, 3)),
        (X, slice(&slice("x", 0, 0, 2), 1, 0, 2)),
        (X, slice(&slice("x", 0, 0, 1), 0, 0, 1)),
        (X, "tensor.index(x, axis=0, i=0)".to_string()),
        (X, "tensor.index(x, axis=0, i=1)".to_string()),
        (V, "tensor.index(v, axis=0, i=0)".to_string()),
        (row, "tensor.index(x, axis=-1, i=0)".to_string()),
        (open, "tensor.index(x, axis=0, i=0)".to_string()),
    ];
    for (lets, part) in parts {
        let message = refusal(&format!("{lets}tensor.sum({part})\n"));
        let word = if part.starts_with("tensor.index") {
            "tensor.index"
        } else {
            "tensor.slice"
        };
        assert!(message.contains(word), "{part}: {message}");
        assert!(message.contains("no rule for it"), "{part}: {message}");
    }
    // The positions of a gather are a value, not a part of the instruction.
    let i = "let i: tensor<i32[1]> = 0;\n";
    let message = refusal(&format!(
        "{row}{i}tensor.sum(tensor.gather(x, axis=0, idx=i))\n"
    ));
    assert!(message.contains("gather"), "{message}");
}

/// Differentiate the sum of what `part` reads from a tensor of the shape `dims`.
fn part_of(dims: &[usize], part: impl FnOnce(ValueId, ValueId) -> Instr) -> Result<(), String> {
    let mut ir = IRModule::new();
    let (src, dst, sum) = (ir.fresh(), ir.fresh(), ir.fresh());
    let shape = dims.iter().map(|n| ShapeDim::Known(*n)).collect();
    ir.instrs
        .push(Instr::ConstTensor(src, DType::F32, shape, Some(1.0)));
    ir.instrs.push(part(dst, src));
    ir.instrs.push(Instr::Sum {
        dst: sum,
        src: dst,
        axes: Vec::new(),
        keepdims: false,
    });
    ir.instrs.push(Instr::Output(sum));
    let done = differentiate_function(&ir, "main");
    done.map(|_| ()).map_err(|e| e.to_string())
}

#[test]
fn an_instruction_that_no_source_form_gives_is_judged_too() {
    let spec = |axis, start, end, stride| SliceSpec {
        axis,
        start,
        end,
        stride,
    };
    let cut = |dims: Vec<SliceSpec>| part_of(&[2, 3], |dst, src| Instr::Slice { dst, src, dims });
    assert_eq!(cut(vec![spec(1, 0, None, 1)]), Ok(()));
    assert_eq!(
        cut(vec![spec(0, 0, Some(2), 1), spec(1, 0, Some(3), 1)]),
        Ok(())
    );
    for part in [
        vec![spec(1, 1, None, 1)],
        vec![spec(1, 0, None, 2)],
        vec![spec(2, 0, None, 1)],
        vec![spec(-3, 0, None, 1)],
        vec![spec(0, 0, Some(2), 1), spec(1, 0, Some(2), 1)],
    ] {
        let why = cut(part.clone()).expect_err("a part");
        assert!(why.contains("tensor.slice"), "{part:?}: {why}");
    }
    let take = |dims: &[usize], indices: &[(i64, i64)]| {
        let indices = indices.iter();
        let indices = indices
            .map(|&(axis, index)| IndexSpec { axis, index })
            .collect();
        part_of(dims, |dst, src| Instr::Index { dst, src, indices })
    };
    assert_eq!(take(&[1, 3], &[(0, 0)]), Ok(()));
    for (dims, indices) in [
        (&[1, 3][..], &[(0, 1)][..]),
        (&[1, 3], &[(2, 0)]),
        (&[1, 3], &[(0, 0), (1, 0)]),
        (&[1, 1], &[(0, 0), (1, 0)]),
        (&[1, 3], &[]),
    ] {
        let why = take(dims, indices).expect_err("a part");
        assert!(why.contains("tensor.index"), "{indices:?}: {why}");
    }
}
