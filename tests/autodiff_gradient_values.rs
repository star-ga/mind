// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! Each gradient equals finite differences and the tree evaluator, or is refused.

#![cfg(feature = "autodiff")]

#[path = "autodiff_gradient_values/dense.rs"]
mod dense;

use std::collections::{BTreeMap, HashMap};

use dense::{Dense, Values, known, run};
use libmind::ir::{IRModule, Instr, ValueId};
use libmind::types::{ConvPadding, DType, ShapeDim};
use libmind::{
    CompileOptions, GradientResult, compile_source, differentiate_function, eval, parser,
};

fn compiled(source: &str, enable_autodiff: bool) -> Result<libmind::CompileProducts, String> {
    let func = Some("main".to_string());
    let opts = CompileOptions {
        func,
        enable_autodiff,
        ..Default::default()
    };
    compile_source(source, &opts).map_err(|e| e.to_string())
}

/// The primal and its gradient, over the way that `mindc --autodiff` takes.
fn differentiated(source: &str) -> (IRModule, GradientResult) {
    let products = compiled(source, true).unwrap_or_else(|e| panic!("{source}\n{e}"));
    (products.ir, products.grad.expect("a gradient"))
}

fn refusal(source: &str) -> String {
    compiled(source, false).unwrap_or_else(|e| panic!("the primal must compile: {source}\n{e}"));
    match compiled(source, true) {
        Ok(_) => panic!("expected a refusal: {source}"),
        Err(message) => message,
    }
}

/// Different values of both signs, none near 0.
fn inputs(module: &IRModule) -> Values {
    let leaf = |instr: &Instr| match instr {
        Instr::ConstTensor(id, _, shape, _) => {
            let mut leaf = Dense::build(known(shape), |_| 0.0);
            for (i, slot) in leaf.data.iter_mut().enumerate() {
                let size = 0.5 + 0.37 * ((i * 7 + id.0 * 5) % 11) as f64;
                *slot = if (i + id.0) % 3 == 1 { -size } else { size };
            }
            Some((*id, leaf))
        }
        _ => None,
    };
    module.instrs.iter().filter_map(leaf).collect()
}

fn result_sum(module: &IRModule, leaves: &Values) -> f64 {
    let output = module.instrs.iter().rev().find_map(|i| match i {
        Instr::Output(id) => Some(*id),
        _ => None,
    });
    run(module, leaves)[&output.expect("an output")]
        .data
        .iter()
        .sum()
}

/// Compare the gradient of each input tensor with finite differences.
fn check(name: &str, primal: &IRModule, result: &GradientResult) {
    let leaves = inputs(primal);
    let values = run(&result.gradient_module, &leaves);
    assert!(!leaves.is_empty(), "{name}: a program with an input");
    for (id, leaf) in &leaves {
        let grad = result.gradients.get(id);
        let grad = &values[grad.unwrap_or_else(|| panic!("{name}: no gradient for {id:?}"))];
        assert_eq!(
            grad.dims, leaf.dims,
            "{name}: shape of the gradient of {id:?}"
        );
        for i in 0..leaf.data.len() {
            let h = 1e-5;
            let moved = |by: f64| {
                let mut leaves = leaves.clone();
                leaves.get_mut(id).expect("the leaf").data[i] += by;
                result_sum(primal, &leaves)
            };
            let want = (moved(h) - moved(-h)) / (2.0 * h);
            let got = grad.data[i];
            assert!(
                (got - want).abs() <= 1e-6 * want.abs().max(1.0),
                "{name}: gradient of {id:?} at {i} is {got}, finite differences give {want}"
            );
        }
    }
}

fn check_source(source: &str) {
    let (primal, result) = differentiated(source);
    check(source, &primal, &result);
}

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
    let (primal, result) = differentiated(source);
    let squares = result.gradient_module.instrs.iter().filter(
        |i| matches!(i, Instr::BinOp { op: libmind::ir::BinOp::Mul, lhs, rhs, .. } if lhs == rhs),
    );
    assert_eq!(
        squares.count(),
        0,
        "the gradient of a quotient squares a value"
    );
    check(source, &primal, &result);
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
    for (stride_h, stride_w, padding) in [
        (1, 1, ConvPadding::Valid),
        (2, 1, ConvPadding::Same),
        (1, 2, ConvPadding::Same),
    ] {
        // `relu` before the convolution: the input shape comes from its source.
        let mut ir = IRModule::new();
        let x = tensor(&mut ir, &[2, 4, 5, 2]);
        let filter = tensor(&mut ir, &[2, 3, 2, 3]);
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
        check("conv2d", &ir, &result);
    }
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
    let whole = "let x: tensor<i32[3]> = 7;\nlet y: tensor<i32[3]> = 2;\n";
    assert!(refusal(&format!("{whole}x / y\n")).contains("integer division"));
    assert!(refusal(&format!("{whole}tensor.mean(x)\n")).contains("not floating point"));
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

/// The gradient of the tree evaluator: shape and value for each name.
fn tree_gradient(source: &str) -> BTreeMap<String, (Vec<usize>, Option<f64>)> {
    let module = parser::parse(source).expect("parse");
    let mut env = HashMap::new();
    match eval::eval_module_value_with_env(&module, &mut env, Some(source)) {
        Ok(eval::Value::GradMap(map)) => map
            .into_iter()
            .map(|(name, t)| (name.0, (known(&t.shape), t.fill)))
            .collect(),
        other => panic!("{source}\n{other:?}"),
    }
}

/// One row for each rule that both engines have: inputs, loss.
const BOTH: &[(&str, &str)] = &[
    ("x: 2,3 = 3; y: 2,3 = 2", "tensor.sum(x + y)"),
    ("x: 2,3 = 3; y: 3 = 2", "tensor.sum(x - y)"),
    ("x: 2,3 = 3; y: 2,1 = 2", "tensor.sum(x * y)"),
    ("x: 2,3 = 3; y: 3 = 2", "tensor.sum(x / y)"),
    ("x: 2,3 = 3; y: 2,3 = 2", "tensor.sum(x * x + x * y)"),
    ("x: 2,3 = 3", "tensor.sum(x * 3)"),
    ("x: 3 = 3", "tensor.mean(x, axes=[0])"),
    ("x: 300 = 3", "tensor.mean(x, axes=[0])"),
    ("x: 2,3 = 3", "tensor.mean(x)"),
    (
        "x: 2,3 = 3",
        "tensor.sum(tensor.mean(x, axes=[1], keepdims=true))",
    ),
    ("x: 2,3 = 3", "tensor.sum(tensor.sum(x, axes=[0]))"),
    ("x: 2,3 = 3", "tensor.sum(tensor.reshape(x, (3,2)))"),
    ("x: 2,3 = 3", "tensor.sum(tensor.expand_dims(x, axis=1))"),
    ("x: 1,3 = 3", "tensor.sum(tensor.squeeze(x, axes=[0]))"),
    (
        "x: 2,3 = 3; y: 3,2 = 2",
        "tensor.sum(tensor.transpose(x) * y)",
    ),
    ("x: 2,3 = 3; y: 2,3 = 2", "tensor.sum(tensor.relu(x) * y)"),
    ("x: 2,3 = 0", "tensor.sum(tensor.relu(x))"),
    ("x: 3 = 3; y: 3 = 2", "tensor.dot(x, y)"),
    ("x: 2,3 = 3; y: 3,4 = 2", "tensor.sum(tensor.matmul(x, y))"),
    ("x: 2,3 = 3; y: 3,4 = 2", "tensor.sum(tensor.dot(x, y))"),
];

#[test]
fn both_engines_give_the_same_gradient() {
    for (leaves, loss) in BOTH {
        let mut lets = String::new();
        let mut names = Vec::new();
        for leaf in leaves.split("; ") {
            let (name, rest) = leaf.split_once(": ").expect("a name");
            let (dims, fill) = rest.split_once(" = ").expect("a value");
            lets += &format!("let {name}: Tensor[f32,({dims})] = {fill};\n");
            names.push(name);
        }
        let (primal, result) = differentiated(&format!("{lets}{loss}\n"));
        let tree = tree_gradient(&format!("{lets}grad({loss}, wrt=[{}])\n", names.join(", ")));
        let values = run(&result.gradient_module, &Values::new());
        let ids: Vec<ValueId> = inputs(&primal).into_keys().collect();
        assert_eq!(
            (ids.len(), tree.len()),
            (names.len(), names.len()),
            "{loss}"
        );
        for (id, name) in ids.iter().zip(&names) {
            let got = &values[&result.gradients[id]];
            let (dims, fill) = &tree[*name];
            assert_eq!(&got.dims, dims, "{loss}: shape of the gradient of {name}");
            let want = fill.unwrap_or_else(|| panic!("{loss}: no value for {name}"));
            for value in &got.data {
                let near = (value - want).abs() <= 1e-9 * want.abs().max(1.0);
                assert!(near, "{loss}: gradient of {name} is {value} and {want}");
            }
        }
    }
}

#[test]
fn the_tree_evaluator_refuses_modulo_and_comparisons() {
    for op in ["%", "<", "=="] {
        let source = format!("let x: Tensor[f32,()] = 3;\ngrad(x {op} 2, wrt=[x])\n");
        let module = parser::parse(&source).expect("parse");
        let got = eval::eval_module_value_with_env(&module, &mut HashMap::new(), Some(&source));
        assert!(got.is_err(), "{source} gave {got:?}");
    }
}
