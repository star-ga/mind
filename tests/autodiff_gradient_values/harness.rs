// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! Compile a program, differentiate it and check its gradient map.

use libmind::ir::{IRModule, Instr};
use libmind::{CompileOptions, GradientResult, compile_source};

use super::dense::{Dense, Kind, Values, kinds, known, run};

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
pub fn differentiated(source: &str) -> (IRModule, GradientResult) {
    let products = compiled(source, true).unwrap_or_else(|e| panic!("{source}\n{e}"));
    (products.ir, products.grad.expect("a gradient"))
}

pub fn refusal(source: &str) -> String {
    compiled(source, false).unwrap_or_else(|e| panic!("the primal must compile: {source}\n{e}"));
    match compiled(source, true) {
        Ok(_) => panic!("expected a refusal: {source}"),
        Err(message) => message,
    }
}

/// Different values of both signs, none near 0.
pub fn inputs(module: &IRModule) -> Values {
    let leaf = |instr: &Instr| {
        let (id, dims) = match instr {
            Instr::ConstTensor(id, _, shape, _) => (*id, known(shape)),
            Instr::ConstF64(id, _) => (*id, Vec::new()),
            _ => return None,
        };
        let mut leaf = Dense::build(dims, |_| 0.0);
        for (i, slot) in leaf.data.iter_mut().enumerate() {
            let size = 0.5 + 0.37 * ((i * 7 + id.0 * 5) % 11) as f64;
            *slot = if (i + id.0) % 3 == 1 { -size } else { size };
        }
        Some((id, leaf))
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

/// Compare the gradient of each input tensor and of each float input with
/// finite differences. The gradient module holds the primal and its output.
pub fn check(name: &str, result: &GradientResult) {
    let module = &result.gradient_module;
    let mut leaves = inputs(module);
    leaves.retain(|id, _| result.gradients.contains_key(id));
    let values = run(module, &leaves);
    let types = kinds(module);
    assert!(!leaves.is_empty(), "{name}: a program with an input");
    for (id, leaf) in &leaves {
        let grad = &result.gradients[id];
        if types[id] == Kind::Float {
            assert_ne!(types[grad], Kind::Whole, "{name}: type of {grad:?}");
        } else {
            assert_eq!(types[grad], types[id], "{name}: type of {grad:?}");
        }
        let grad = &values[grad];
        assert_eq!(
            grad.dims, leaf.dims,
            "{name}: shape of the gradient of {id:?}"
        );
        for i in 0..leaf.data.len() {
            let h = 1e-5;
            let moved = |by: f64| {
                let mut leaves = leaves.clone();
                leaves.get_mut(id).expect("the leaf").data[i] += by;
                result_sum(module, &leaves)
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

/// The input tensors of the program: each must have an entry in the map.
pub fn check_source(source: &str) {
    let (primal, result) = differentiated(source);
    for id in inputs(&primal).keys() {
        assert!(
            result.gradients.contains_key(id),
            "{source}: {id:?} is missing"
        );
    }
    check(source, &result);
}
