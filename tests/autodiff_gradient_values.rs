// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! Each gradient equals finite differences, or the program is refused.

#![cfg(feature = "autodiff")]

#[path = "autodiff_gradient_values/dense.rs"]
mod dense;
#[path = "autodiff_gradient_values/harness.rs"]
mod harness;
#[path = "autodiff_gradient_values/whole.rs"]
mod whole;

use dense::{Values, run};
use harness::{check, check_source, differentiated, inputs, refusal};
use libmind::differentiate_function;
use libmind::ir::{IRModule, Instr, ValueId};
use libmind::types::{ConvPadding, DType, ShapeDim};

const X: &str = "let x: tensor<f32[2,3]> = 1;\n";
fn check_all(lets: &str, results: &[&str]) {
    for result in results {
        check_source(&format!("{lets}{result}\n"));
    }
}

#[test]
fn mean_divides_by_the_number_of_averaged_elements() {
    check_source("let x: tensor<f32[3]> = 1;\ntensor.mean(x, axes=[0])\n");
    check_source("let x: tensor<f32[300]> = 1;\ntensor.mean(x, axes=[0])\n");
    check_all(
        X,
        &[
            "tensor.mean(x, axes=[0])",
            "tensor.mean(x, axes=[1])",
            "tensor.mean(x, axes=[-1])",
            "tensor.mean(x, axes=[0,1])",
            "tensor.mean(x, axes=[1], keepdims=true)",
            "tensor.mean(x)",
            "tensor.sum(tensor.mean(x * x, axes=[0]) * tensor.mean(x, axes=[0]))",
        ],
    );
}

#[test]
fn sum_gives_each_source_element_its_gradient() {
    check_all(
        X,
        &[
            "tensor.sum(x)",
            "tensor.sum(x, axes=[0])",
            "tensor.sum(x, axes=[1])",
            "tensor.sum(x, axes=[-2])",
            "tensor.sum(x, axes=[0,1])",
            "tensor.sum(x, axes=[1], keepdims=true)",
            "tensor.sum(tensor.sum(x, axes=[1]) * tensor.sum(x, axes=[1]))",
        ],
    );
}

#[test]
fn elementwise_gradients_are_summed_over_the_broadcast_axes() {
    for other in ["3", "1", "2,1", "4,2,3", "4,1,1", ""] {
        let lets = format!("{X}let y: tensor<f32[{other}]> = 2;\n");
        check_all(&lets, &["x + y", "y - x", "x * y", "x / y", "y / x"]);
    }
}

#[test]
fn a_number_and_a_tensor_have_the_right_gradients() {
    check_all(X, &["x * 3", "3 - x", "x / 4", "6 / x", "x + 1"]);
    // The number is an input of the module too: its gradient has no axis.
    let (primal, result) = differentiated(&format!("{X}tensor.sum(x * 3)\n"));
    let number = primal.instrs.iter().find_map(|i| match i {
        Instr::ConstI64(id, 3) => Some(*id),
        _ => None,
    });
    let leaves = inputs(&primal);
    let got = &run(&result.gradient_module, &leaves)[&result.gradients[&number.expect("the 3")]];
    let want: f64 = leaves.values().flat_map(|leaf| &leaf.data).sum();
    assert_eq!(got.dims, Vec::<usize>::new());
    assert!((got.data[0] - want).abs() < 1e-9, "{got:?} is not {want}");
}

#[test]
fn a_value_used_two_times_gets_both_parts() {
    check_all(
        X,
        &["x * x", "x / (x * x)", "tensor.sum(x * x * x)", "x - x * x"],
    );
    let row = "let x: tensor<f32[3]> = 1;\nlet y: tensor<f32[2,3]> = 1;\n";
    check_all(row, &["x * y + x", "x * x - x * y"]);
}

#[test]
fn division_keeps_its_value_where_the_square_of_the_divisor_has_none() {
    // In f32 the square of 1e20 is infinite; for a = b it is -1e-20.
    let source = "let x: tensor<f32[1]> = 1;\nlet y: tensor<f32[1]> = 1;\nx / y\n";
    let (_, result) = differentiated(source);
    let squares = result.gradient_module.instrs.iter().filter(
        |i| matches!(i, Instr::BinOp { op: libmind::ir::BinOp::Mul, lhs, rhs, .. } if lhs == rhs),
    );
    assert_eq!(
        squares.count(),
        0,
        "the gradient of a quotient squares a value"
    );
    check(source, &result);
}

#[test]
fn matmul_and_dot_gradients() {
    let two = format!("{X}let y: tensor<f32[3,4]> = 2;\n");
    check_all(
        &two,
        &[
            "tensor.matmul(x, y)",
            "tensor.sum(tensor.matmul(x, y))",
            "tensor.dot(x, y)",
        ],
    );
    let vectors = "let x: tensor<f32[3]> = 1;\nlet y: tensor<f32[3]> = 2;\n";
    check_all(vectors, &["tensor.dot(x, y)", "tensor.dot(x, x + y)"]);
}

#[test]
fn shape_operations_give_the_gradient_the_shape_of_the_source() {
    let cube = "let x: tensor<f32[2,3,4]> = 1;\nlet y: tensor<f32[3,4,2]> = 1;\n";
    check_all(cube, &["tensor.transpose(x, axes=[1,2,0]) * y"]);
    let line = "let x: tensor<f32[1,3]> = 1;\nlet y: tensor<f32[3]> = 2;\n";
    check_all(
        line,
        &["tensor.squeeze(x, axes=[0]) * y", "tensor.squeeze(x) * y"],
    );
    check_all(
        line,
        &[
            "x * tensor.expand_dims(y, axis=0)",
            "tensor.expand_dims(y, axis=1) * x",
        ],
    );
    let turned = format!("{X}let y: tensor<f32[3,2]> = 1;\n");
    check_all(
        &turned,
        &["tensor.transpose(x) * y", "tensor.reshape(x, (3,2)) * y"],
    );
}

#[test]
fn relu_gradient_is_zero_at_zero_and_below() {
    check_all(X, &["tensor.relu(x)", "tensor.sum(tensor.relu(x) * x)"]);
    let zero = "let x: tensor<f32[3]> = 0;\ntensor.sum(tensor.relu(x))\n";
    let (_, result) = differentiated(zero);
    let grad = result.gradients.values().next().expect("the gradient of x");
    let got = &run(&result.gradient_module, &Values::new())[grad];
    assert_eq!((&got.dims, &got.data), (&vec![3], &vec![0.0; 3]));
}

#[test]
fn a_layer_with_a_loss_has_the_right_gradients() {
    check_source(
        "let x: tensor<f32[4,3]> = 1;\nlet w: tensor<f32[3,2]> = 1;\nlet b: tensor<f32[2]> = 1;\n\
         tensor.mean(tensor.relu(tensor.matmul(x, w) + b) / 2)\n",
    );
}

fn tensor(ir: &mut IRModule, dims: &[usize]) -> ValueId {
    let shape = dims.iter().map(|n| ShapeDim::Known(*n)).collect();
    let id = ir.fresh();
    ir.instrs
        .push(Instr::ConstTensor(id, DType::F32, shape, Some(1.0)));
    id
}

#[test]
fn conv2d_gradients() {
    let small: [&[usize]; 2] = [&[2, 4, 5, 2], &[2, 3, 2, 3]];
    let larger_filter: [&[usize]; 2] = [&[1, 2, 2, 1], &[5, 3, 1, 1]];
    for ([image, kernel], stride_h, stride_w, padding) in [
        (small, 1, 1, ConvPadding::Valid),
        (small, 2, 1, ConvPadding::Same),
        (small, 1, 2, ConvPadding::Same),
        (larger_filter, 1, 1, ConvPadding::Same),
    ] {
        // `relu` before the convolution: the input shape comes from its source.
        let mut ir = IRModule::new();
        let x = tensor(&mut ir, image);
        let filter = tensor(&mut ir, kernel);
        let (input, dst) = (ir.fresh(), ir.fresh());
        ir.instrs.push(Instr::Relu { dst: input, src: x });
        ir.instrs.push(Instr::Conv2d {
            dst,
            input,
            filter,
            stride_h,
            stride_w,
            padding,
        });
        ir.instrs.push(Instr::Output(dst));
        let result = differentiate_function(&ir, "main").expect("conv2d differentiates");
        check("conv2d", &result);
    }
}

#[test]
fn every_element_type_and_rank_keeps_its_type() {
    let cube = "let x: tensor<f64[2,3,4]> = 1;\nlet y: tensor<f64[3,1]> = 1;\n";
    check_all(
        cube,
        &[
            "tensor.mean(x * y, axes=[0,2])",
            "tensor.mean(x, axes=[1], keepdims=true) / y",
            "tensor.relu(x) - y",
            "tensor.sum(tensor.transpose(x, axes=[-1,0,1]), axes=[0])",
        ],
    );
    let whole = "let x: tensor<i64[2,3]> = 1;\nlet y: tensor<i64[3]> = 1;\n";
    check_all(whole, &["x * x - y", "tensor.sum(x * y, axes=[1])", "x"]);
    check_all(
        "let x: f64 = 2.0;\n",
        &["x * x + x", "x / 4.0", "1.0 - x", "x + x"],
    );
}

#[test]
fn an_input_that_the_result_does_not_read_has_the_gradient_zero() {
    let two = format!("{X}let unused: tensor<f64[4]> = 1;\n");
    check_all(&two, &["tensor.sum(x)", "5"]);
}

/// The gradient of the `let` with the value `value` in a script.
fn number_gradient(source: &str, value: i64) -> f64 {
    let (_, result) = differentiated(source);
    let instrs = &result.gradient_module.instrs;
    let named = instrs.iter().find_map(|i| match i {
        Instr::ConstI64(id, v) if *v == value => Some(*id),
        _ => None,
    });
    let id = named.unwrap_or_else(|| panic!("{source}: no {value}"));
    run(&result.gradient_module, &Values::new())[&result.gradients[&id]]
        .data
        .iter()
        .sum()
}

#[test]
fn a_named_number_is_an_input_of_the_operations_that_read_it() {
    let x = "let x: tensor<f32[2]> = 2;\n";
    assert_eq!(number_gradient("let a = 3;\na * a\n", 3), 6.0);
    let two = format!("let a = 3;\n{x}tensor.sum(x * (a * a))\n");
    assert_eq!(number_gradient(&two, 3), 24.0);
    let chain = format!("let a = 3;\nlet b = a + 1;\n{x}tensor.sum(x * b)\n");
    assert_eq!(number_gradient(&chain, 3), 4.0);
    // Bare numbers are worked out first, and are no inputs: 7 / 2 is 3.
    let bare = format!("{x}tensor.sum(x * (7 / 2 + 1))\n");
    let (_, result) = differentiated(&bare);
    assert_eq!(result.gradients.len(), 2, "{result}");
    check(&bare, &result);
    let divided = refusal(&format!("let a = 7;\n{x}tensor.sum(x * (a / 2))\n"));
    assert!(divided.contains("integer division"), "{divided}");
}

#[test]
fn the_body_of_main_is_differentiated() {
    // (x + 1)^2 at x = 3: the gradient is 2x + 2.
    let hello = include_str!("../examples/hello_tensor.mind");
    let (_, result) = differentiated(hello);
    let (x, _) = result
        .gradients
        .first_key_value()
        .expect("the gradient of x");
    let got = &run(&result.gradient_module, &Values::new())[&result.gradients[x]];
    assert_eq!(got.data, [8.0]);
    check(hello, &result);
    let tail = "fn main() -> tensor<f32[3]> {\n    let x: tensor<f32[3]> = 2;\n    x * x\n}\n";
    check("a tail expression", &differentiated(tail).1);
}

#[test]
fn a_program_without_a_result_to_differentiate_is_refused() {
    let square = "fn f(a: i64) -> i64 {\n    return a * a;\n}\n";
    for (source, text) in [
        (format!("{X}0\n"), "constant 0"),
        (square.to_string(), "constant 0"),
        (format!("{X}x * x\n{square}"), "constant 0"),
        (
            "fn main() -> i64 {\n    return 0;\n}\n".to_string(),
            "constant 0",
        ),
        (
            "fn main(argc: i64, argv: i64) -> i64 {\n    return argc * argc + argv * 0;\n}\n".to_string(),
            "a parameter of the function",
        ),
        (
            "fn main() {\n    let x: f64 = 3.0;\n    let y = x * x;\n}\n".to_string(),
            "returns no value",
        ),
        (
            "fn main() -> f64 {\n    let x: f64 = 3.0;\n    if x > 2.0 {\n        return x;\n    }\n    return x * x;\n}\n".to_string(),
            "an early return",
        ),
        (
            include_str!("fixtures/autodiff.mind").to_string(),
            "constant 0",
        ),
    ] {
        let message = refusal(&source);
        assert!(message.contains(text), "{source}{message}");
    }
}

#[test]
fn a_refusal_names_its_reason() {
    let mut ir = IRModule::new();
    let (lhs, rhs, dst) = (tensor(&mut ir, &[2]), ir.fresh(), ir.fresh());
    let shape = vec![ShapeDim::Known(2)];
    ir.instrs
        .push(Instr::ConstTensor(rhs, DType::F64, shape, None));
    let op = libmind::ir::BinOp::Mul;
    ir.instrs.push(Instr::BinOp { dst, op, lhs, rhs });
    ir.instrs.push(Instr::Output(dst));
    let mixed = differentiate_function(&ir, "main").unwrap_err().to_string();
    assert!(mixed.contains("element types F32 and F64"), "{mixed}");

    let mut ir = IRModule::new();
    let (grad, dst) = (tensor(&mut ir, &[2]), ir.fresh());
    let src = grad;
    ir.instrs.push(Instr::ReluGrad { dst, grad, src });
    ir.instrs.push(Instr::Output(dst));
    let second = differentiate_function(&ir, "main").unwrap_err().to_string();
    assert!(second.contains("relu_grad"), "{second}");

    let mut ir = IRModule::new();
    let (input, filter) = (
        tensor(&mut ir, &[1, 2, 2, 1]),
        tensor(&mut ir, &[5, 3, 1, 1]),
    );
    let dst = ir.fresh();
    ir.instrs.push(Instr::Conv2d {
        dst,
        input,
        filter,
        stride_h: 1,
        stride_w: 1,
        padding: ConvPadding::Valid,
    });
    ir.instrs.push(Instr::Output(dst));
    let large = differentiate_function(&ir, "main").unwrap_err().to_string();
    assert!(large.contains("not larger than the input"), "{large}");

    let mut ir = IRModule::new();
    let (a, b, dst) = (
        tensor(&mut ir, &[5, 2, 3]),
        tensor(&mut ir, &[3, 4]),
        ir.fresh(),
    );
    ir.instrs.push(Instr::MatMul { dst, a, b });
    ir.instrs.push(Instr::Output(dst));
    let rank = differentiate_function(&ir, "main").unwrap_err().to_string();
    assert!(rank.contains("rank 2 only"), "{rank}");
}

#[test]
fn what_has_no_right_gradient_is_refused() {
    let picks = format!("{X}let i: tensor<i32[2]> = 0;\n");
    for (result, word) in [
        ("tensor.sum(tensor.index(x, axis=0, i=1))", "tensor.index"),
        (
            "tensor.sum(tensor.slice(x, axis=1, start=0, end=2))",
            "tensor.slice",
        ),
        ("tensor.sum(tensor.gather(x, axis=1, idx=i))", "gather"),
    ] {
        let message = refusal(&format!("{picks}{result}\n"));
        assert!(message.contains(word), "{message}");
        assert!(message.contains("no rule for it"), "{message}");
    }
    for dtype in ["i32", "i64"] {
        let whole = format!("let x: tensor<{dtype}[3]> = 7;\nlet y: tensor<{dtype}[3]> = 2;\n");
        assert!(refusal(&format!("{whole}x / y\n")).contains("integer division"));
        assert!(refusal(&format!("{whole}tensor.mean(x)\n")).contains("not floating point"));
    }
    let none = refusal("let x: tensor<f32[0,3]> = 1;\ntensor.mean(x, axes=[0])\n");
    assert!(none.contains("or it is 0"), "{none}");
    let open = refusal("let x: tensor<f32[N,3]> = 1;\ntensor.mean(x, axes=[0])\n");
    assert!(open.contains("not statically known"), "{open}");
}

#[test]
fn a_symbolic_extent_that_no_rule_needs_is_no_refusal() {
    let (_, result) =
        differentiated("let x: tensor<f32[N,3]> = 1;\ntensor.mean(x * x, axes=[1])\n");
    let grad = result.gradients.values().next().expect("the gradient of x");
    assert!(result.gradient_module.instrs.iter().any(
        |i| matches!(i, Instr::BinOp { dst, op: libmind::ir::BinOp::Add, .. } if dst == grad)
    ));
}
