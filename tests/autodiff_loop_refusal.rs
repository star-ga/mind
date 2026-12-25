// Copyright 2026 STARGA Inc. Licensed under the Apache License, Version 2.0.
//
//! Row 200 (public issue #412): the reverse pass must REFUSE a program whose
//! input-to-output path runs through an instruction it cannot differentiate
//! (a `while`/`for` loop first of all), never return an EMPTY gradient map.
//!
//! A counted loop has a gradient (`autodiff_loop_gradients.rs`). This file pins the
//! fail-closed contract for the rest and the controls that must keep working.

#![cfg(all(feature = "autodiff", feature = "std-surface"))]

use libmind::eval::lower;
use libmind::ir::{BinOp, IRModule, Instr, ValueId, verify_module};
use libmind::parser;
use libmind::types::{DType, ShapeDim};
use libmind::{AutodiffError, differentiate_function};

fn leaf(ir: &mut IRModule) -> ValueId {
    let id = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        id,
        DType::F32,
        vec![ShapeDim::Known(1), ShapeDim::Known(1)],
        Some(2.0),
    ));
    id
}

fn mul(ir: &mut IRModule, lhs: ValueId, rhs: ValueId) -> ValueId {
    let dst = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst,
        op: BinOp::Mul,
        lhs,
        rhs,
    });
    dst
}

fn sum_output(ir: &mut IRModule, src: ValueId) {
    let dst = ir.fresh();
    ir.instrs.push(Instr::Sum {
        dst,
        src,
        axes: vec![],
        keepdims: false,
    });
    ir.instrs.push(Instr::Output(dst));
}

/// `while { x = x * a }` with one carried var; returns the loop's exit id.
fn one_var_loop(ir: &mut IRModule, a: ValueId) -> ValueId {
    let cond = ir.fresh();
    let post = ir.fresh();
    let exit = ir.fresh();
    ir.instrs.push(Instr::While {
        cond_id: cond,
        cond_instrs: vec![Instr::ConstI64(cond, 0)],
        body: vec![Instr::BinOp {
            dst: post,
            op: BinOp::Mul,
            lhs: a,
            rhs: a,
        }],
        live_vars: vec![("x".to_string(), post)],
        init_ids: vec![a],
        exit_ids: vec![exit],
    });
    exit
}

fn refusal(ir: &IRModule) -> AutodiffError {
    verify_module(ir).expect("primal module is well formed");
    match differentiate_function(ir, "main") {
        Ok(r) => panic!("expected a refusal, got gradients {:?}", r.gradients),
        Err(e) => e,
    }
}

#[test]
fn while_on_the_input_output_path_is_refused() {
    let mut ir = IRModule::new();
    let a = leaf(&mut ir);
    let exit = one_var_loop(&mut ir, a);
    sum_output(&mut ir, exit);

    let msg = refusal(&ir).to_string();
    assert!(
        msg.contains("while/for loop"),
        "error must name the loop: {msg}"
    );
}

#[test]
fn for_lowered_issue_reproducer_is_differentiated() {
    // The issue #412 program, lowered by the real front end (`for` -> `while`). Its loop is
    // counted, so it is unrolled: one iteration of `x = x * a` is `a * a`.
    let src = "let a: Tensor[f32,(1,1)] = 2;\n\
               let mut x = a;\n\
               for i in 0..1 { x = x * a };\n\
               tensor.sum(x)";
    let module = parser::parse(src).expect("parse");
    let ir = lower::lower_to_ir(&module).expect("lower");
    assert!(
        ir.instrs.iter().any(|i| matches!(i, Instr::While { .. })),
        "the reproducer must lower to a While"
    );
    let result = differentiate_function(&ir, "main").expect("a counted loop");
    let rest = &result.gradient_module.instrs;
    assert!(!rest.iter().any(|i| matches!(i, Instr::While { .. })));
    assert!(!result.gradients.is_empty(), "a gradient for the input");
}

#[test]
fn straight_line_square_control_still_differentiates() {
    let mut ir = IRModule::new();
    let a = leaf(&mut ir);
    let sq = mul(&mut ir, a, a);
    sum_output(&mut ir, sq);

    let result = differentiate_function(&ir, "main").expect("straight line differentiates");
    let grad = result.gradients.get(&a).expect("gradient for a");
    // d(a*a)/da = a + a: an Add of two `upstream * a` products.
    let adds = result
        .gradient_module
        .instrs
        .iter()
        .any(|i| matches!(i, Instr::BinOp { dst, op: BinOp::Add, .. } if dst == grad));
    assert!(adds, "gradient of a*a must accumulate two paths");
}

#[test]
fn loop_off_the_input_output_path_still_differentiates() {
    let mut ir = IRModule::new();
    let a = leaf(&mut ir);
    let _unused_exit = one_var_loop(&mut ir, a);
    let sq = mul(&mut ir, a, a);
    sum_output(&mut ir, sq);

    let result = differentiate_function(&ir, "main").expect("loop off the path is not a refusal");
    assert!(result.gradients.contains_key(&a), "gradient for a");
}

#[test]
fn call_on_the_input_output_path_is_refused() {
    let mut ir = IRModule::new();
    let a = leaf(&mut ir);
    let dst = ir.fresh();
    ir.instrs.push(Instr::Call {
        dst,
        name: "f".to_string(),
        args: vec![a],
        resolved_callee: None,
    });
    sum_output(&mut ir, dst);

    let msg = refusal(&ir).to_string();
    assert!(
        msg.contains("function call"),
        "error must name the call: {msg}"
    );
}
#[test]
fn named_variant_carries_the_construct() {
    let mut ir = IRModule::new();
    let a = leaf(&mut ir);
    let exit = one_var_loop(&mut ir, a);
    sum_output(&mut ir, exit);
    // This hand built loop has no counter, and the reason says what to write.
    match refusal(&ir) {
        AutodiffError::UnsupportedLoop { reason } => {
            assert!(reason.starts_with("it has no counter; write "), "{reason}")
        }
        other => panic!("wrong error variant: {other:?}"),
    }
}

/// Whether `--autodiff` gives a gradient of the program, or what it says instead.
fn gradient(source: &str) -> Result<bool, Vec<libmind::diagnostics::Diagnostic>> {
    let opts = libmind::CompileOptions {
        func: Some("main".to_string()),
        enable_autodiff: true,
        ..Default::default()
    };
    libmind::compile_source(source, &opts)
        .map(|products| products.grad.is_some())
        .map_err(|error| error.into_diagnostics(None))
}

/// A `match` that the lowering cannot take stands in the IR as its last arm. Its gradient is
/// not that of the program, so it is refused with the reason and the place that a build gives.
#[test]
fn a_match_that_the_lowering_cannot_take_has_no_gradient() {
    let answer = |value: &str, pattern: &str, looped: bool| {
        let arms = format!("x = match t {{ {pattern} => x * a, _ => x + a }}");
        let body = match looped {
            true => format!("for i in 0..2 {{ {arms} }}"),
            false => arms,
        };
        let source = format!(
            "let t = {value}; let a: Tensor[f32,(1,1)] = 3; let mut x = a; {body}; tensor.sum(x)"
        );
        gradient(&source)
    };
    for looped in [true, false] {
        for (value, pattern) in [("(1, 2)", "(p, q)"), ("(1, 2)", "(1, 2)"), ("1.5", "1.5")] {
            let found = answer(value, pattern, looped).expect_err(pattern);
            assert_eq!(
                found[0].code, "lower::match_pattern_unsupported",
                "{found:?}"
            );
            assert!(found[0].span.is_some(), "a refusal has a place: {found:?}");
        }
    }
    // The control: a pattern that the lowering takes still has a gradient in a loop.
    assert_eq!(answer("7", "7", true).ok(), Some(true));
}

/// What a refusal tells the user to write is taken, for an `f64` too.
#[test]
fn the_advice_for_two_names_with_one_value_is_taken() {
    let program = |zero: &str| {
        format!(
            "fn main() -> f64 {{ let a: f64 = 1.25; let b: f64 = 0.375; let mut y = a; let mut z = a{zero}; for i in 0..3 {{ if i == 1 {{ break; }} y = b; z = b * b; }} return y * a + z; }}"
        )
    };
    let refused = gradient(&program("")).expect_err("one value, two names");
    assert!(
        refused[0].message.contains("or `+ 0.0` for a float"),
        "{refused:?}"
    );
    assert_eq!(gradient(&program(" + 0.0")).ok(), Some(true));
}
