// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! The gradient of the tree evaluator, `grad(...)`: it equals the gradient of
//! the gradient IR for each rule that both have, or the program is refused.

#![cfg(feature = "autodiff")]

#[path = "autodiff_gradient_values/dense.rs"]
mod dense;
#[path = "autodiff_gradient_values/harness.rs"]
#[allow(dead_code)]
mod harness;

use std::collections::{BTreeMap, HashMap};

use dense::{Values, known, run};
use harness::{differentiated, inputs};
use libmind::ir::ValueId;
use libmind::{eval, parser};

fn evaluated(source: &str) -> Result<eval::Value, String> {
    let module = parser::parse(source).expect("parse");
    let value = eval::eval_module_value_with_env(&module, &mut HashMap::new(), Some(source));
    value.map_err(|e| e.to_string())
}

/// The gradient of the tree evaluator: shape and value for each name.
fn tree_gradient(source: &str) -> BTreeMap<String, (Vec<usize>, Option<f64>)> {
    match evaluated(source) {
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
    ("x: 2,3 = 3", "tensor.sum(x * (7 / 2) + x)"),
    ("x: 2,3 = 3; y: 2 = 2", "tensor.sum(x)"),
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

const X: &str = "let x: Tensor[f32,(3)] = 2;\n";

/// The one value of the gradient of `loss` with respect to `name`.
fn slope(lets: &str, loss: &str, name: &str) -> Option<f64> {
    tree_gradient(&format!("{X}{lets}grad({loss}, wrt=[{name}])\n"))[name].1
}

#[test]
fn a_division_of_integer_literals_is_truncated() {
    assert_eq!(slope("", "tensor.sum(x * (7 / 2))", "x"), Some(3.0));
    assert_eq!(
        slope("", "tensor.sum(x * ((7 / 2) * 5 - 1))", "x"),
        Some(14.0)
    );
    assert_eq!(slope("", "tensor.sum(x * 7 / 2)", "x"), Some(3.5));
    assert!(evaluated(&format!("{X}grad(tensor.sum(x * (7 / 0)), wrt=[x])\n")).is_err());
}

#[test]
fn a_name_that_was_bound_again_is_refused() {
    let again = "let x: Tensor[f32,(3)] = 5;\n";
    let later = "let mut z = x;\n";
    for (lets, loss, wrt) in [
        (format!("let y = x * x;\n{again}"), "tensor.sum(y)", "x"),
        (
            format!("let y = x * x;\nlet z = y + 1;\n{again}"),
            "tensor.sum(z)",
            "x",
        ),
        ("let x = x * x;\n".to_string(), "tensor.sum(x)", "x"),
        (
            format!("{later}for i in 0..3 {{ z = z * x; }}\n"),
            "tensor.sum(z)",
            "x",
        ),
        // The new value equals the old one: the values alone do not show it.
        (
            format!("{later}for i in 0..1 {{ z = z * (x / x); }}\n"),
            "tensor.sum(z)",
            "x",
        ),
        (
            "let mut z = x;\nlet y = z * x;\nif 1 > 0 {\n    z = z * 2;\n}\n".to_string(),
            "tensor.sum(y)",
            "z",
        ),
    ] {
        let source = format!("{X}{lets}grad({loss}, wrt=[{wrt}])\n");
        let got = evaluated(&source);
        let refused = matches!(&got, Err(message) if message.contains("was bound again"));
        assert!(refused, "{source}{got:?}");
    }
    // Twins that stay right: another name, and a name bound again before it is read.
    let other = "let y = x * x;\nlet z: Tensor[f32,(3)] = 5;\n";
    assert_eq!(slope(other, "tensor.sum(y)", "x"), Some(4.0));
    let own = "fn f(a: i64) -> i64 {\n    let mut x = a;\n    x = x + 1;\n    return x;\n}\n";
    assert_eq!(slope(own, "tensor.sum(x * x)", "x"), Some(4.0));
    let before = format!("{again}let y = x * x;\n");
    assert_eq!(slope(&before, "tensor.sum(y)", "x"), Some(10.0));
}

#[test]
fn an_annotation_does_not_cut_a_name_from_its_inputs() {
    let lets = "let y: Tensor[f32,(3)] = x * x;\n";
    assert_eq!(slope(lets, "tensor.sum(y)", "x"), Some(4.0));
    assert_eq!(slope(lets, "tensor.sum(y)", "y"), Some(1.0));
}

#[test]
fn a_value_out_of_a_tuple_an_array_or_a_struct_is_not_cut_from_its_inputs() {
    let y = "let y: Tensor[f32,(3)]";
    let field = "struct P {\n    t: Tensor[f32,(3)],\n}\n";
    for (decl, lets) in [
        ("", format!("let t = (x * x, x);\n{y} = t.0;\n")),
        ("", format!("let l = [x * x, x];\n{y} = l[0];\n")),
        (field, format!("let p = P {{ t: x * x }};\n{y} = p.t;\n")),
        ("", format!("{y} = if 1 > 0 {{ x * x }} else {{ x }};\n")),
    ] {
        let source = format!("{decl}{X}{lets}grad(tensor.sum(y), wrt=[x])\n");
        let got = evaluated(&source);
        assert!(got.is_err(), "{source}{got:?}");
    }
    // A call is not followed: the text names the function and says what to write.
    let module = parser::parse("tensor.sum(f(x))\n").expect("parse");
    let mut open = Default::default();
    let refused = eval::autodiff::build_graph_loss(&module.items[0], &HashMap::new(), &mut open);
    let text = refused.map(|_| ()).expect_err("a call has no gradient");
    assert!(
        text.contains("the call of `f`: write out its result"),
        "{text}"
    );
    // Twin: a plain number is no input of the gradient.
    let three = "let n = 3;\nlet v: Tensor[f32,(3)] = n;\n";
    assert_eq!(slope(three, "tensor.sum(v * v)", "v"), Some(6.0));
}

#[test]
fn what_has_no_gradient_is_refused() {
    for loss in ["x % 2", "x < 2", "x == 2"] {
        let source = format!("let x: Tensor[f32,()] = 3;\ngrad({loss}, wrt=[x])\n");
        let got = evaluated(&source);
        assert!(got.is_err(), "{source} gave {got:?}");
    }
    for loss in ["tensor.sum(x / y)", "tensor.mean(x)"] {
        let lets = "let x: Tensor[i32,(3)] = 7;\nlet y: Tensor[i32,(3)] = 2;\n";
        let got = evaluated(&format!("{lets}grad({loss}, wrt=[x])\n"));
        assert!(got.is_err(), "{loss} gave {got:?}");
    }
}
