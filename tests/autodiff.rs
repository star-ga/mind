#![cfg(feature = "autodiff")]

use std::collections::BTreeMap;

use libmind::differentiate_function;
use libmind::ir::{BinOp, IRModule, Instr, ValueId};
use libmind::types::{DType, ShapeDim};

fn scalar_const(ir: &mut IRModule, value: i64) -> ValueId {
    let id = ir.fresh();
    ir.instrs.push(Instr::ConstI64(id, value));
    id
}

fn scalar_tensor(ir: &mut IRModule) -> ValueId {
    let id = ir.fresh();
    ir.instrs
        .push(Instr::ConstTensor(id, DType::F32, vec![], None));
    id
}

fn assert_deterministic(ir: &IRModule) {
    let one = differentiate_function(ir, "main").expect("first differentiation");
    let two = differentiate_function(ir, "main").expect("second differentiation");
    assert_eq!(
        format!("{}", one.gradient_module),
        format!("{}", two.gradient_module)
    );
    assert_eq!(one.gradients, two.gradients);
}

#[test]
fn grad_of_square() {
    let mut ir = IRModule::new();
    let x = scalar_tensor(&mut ir);
    let y = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: y,
        op: BinOp::Mul,
        lhs: x,
        rhs: x,
    });
    ir.instrs.push(Instr::Output(y));

    let result = differentiate_function(&ir, "main").expect("gradients");
    let grad_x = result.gradients.get(&x).expect("gradient for x");
    assert_deterministic(&ir);

    // Gradient for x*x accumulates two paths: d/dx (x*x) = x + x.
    let seen_add =
        result.gradient_module.instrs.iter().any(
            |instr| matches!(instr, Instr::BinOp { dst, op: BinOp::Add, .. } if dst == grad_x),
        );
    assert!(seen_add, "gradient accumulation for x should use addition");
}

#[test]
fn grad_of_relu() {
    let mut ir = IRModule::new();
    let x = scalar_tensor(&mut ir);
    let y = ir.fresh();
    ir.instrs.push(Instr::Relu { dst: y, src: x });
    ir.instrs.push(Instr::Output(y));

    let result = differentiate_function(&ir, "main").expect("gradients");
    assert_deterministic(&ir);

    // ReLU backward must emit a dedicated `ReluGrad` op gated on the original
    // input `x` (dx = grad * step(x)) — not fail with UnsupportedOp nor silently
    // drop the gradient. `x` therefore has a registered gradient.
    result.gradients.get(&x).expect("gradient for x");
    let seen_relu_grad = result
        .gradient_module
        .instrs
        .iter()
        .any(|instr| matches!(instr, Instr::ReluGrad { src, .. } if *src == x));
    assert!(
        seen_relu_grad,
        "relu backward should emit a ReluGrad op gated on the original input"
    );
}

#[test]
fn grad_of_div() {
    let mut ir = IRModule::new();
    let a = scalar_tensor(&mut ir);
    let b = scalar_tensor(&mut ir);
    let c = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: c,
        op: BinOp::Div,
        lhs: a,
        rhs: b,
    });
    ir.instrs.push(Instr::Output(c));

    let result = differentiate_function(&ir, "main").expect("div gradients");
    assert_deterministic(&ir);

    // Quotient rule: da = upstream / b, db = -(upstream * a) / (b * b). Both
    // operands must get gradients — not UnsupportedOp. The backward introduces
    // additional Div nodes beyond the single primal `a / b`.
    result.gradients.get(&a).expect("gradient for a");
    result.gradients.get(&b).expect("gradient for b");
    let div_count = result
        .gradient_module
        .instrs
        .iter()
        .filter(|instr| matches!(instr, Instr::BinOp { op: BinOp::Div, .. }))
        .count();
    assert!(
        div_count >= 2,
        "div backward should add Div nodes beyond the primal, got {div_count}"
    );
}

#[test]
fn grad_of_conv2d() {
    use libmind::types::ConvPadding;

    let mut ir = IRModule::new();
    let input = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        input,
        DType::F32,
        vec![
            ShapeDim::Known(1),
            ShapeDim::Known(8),
            ShapeDim::Known(8),
            ShapeDim::Known(3),
        ],
        None,
    ));
    let filter = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        filter,
        DType::F32,
        vec![
            ShapeDim::Known(3),
            ShapeDim::Known(3),
            ShapeDim::Known(3),
            ShapeDim::Known(16),
        ],
        None,
    ));
    let y = ir.fresh();
    ir.instrs.push(Instr::Conv2d {
        dst: y,
        input,
        filter,
        stride_h: 1,
        stride_w: 1,
        padding: ConvPadding::Same,
    });
    ir.instrs.push(Instr::Output(y));

    let result = differentiate_function(&ir, "main").expect("conv2d gradients");
    assert_deterministic(&ir);

    // Conv2d backward must register gradients for both operands and reuse the
    // existing Conv2dGradInput (dx) + Conv2dGradFilter (dw) ops — not fail with
    // UnsupportedOp.
    result.gradients.get(&input).expect("gradient for input");
    result.gradients.get(&filter).expect("gradient for filter");
    let has_grad_input = result
        .gradient_module
        .instrs
        .iter()
        .any(|i| matches!(i, Instr::Conv2dGradInput { .. }));
    let has_grad_filter = result
        .gradient_module
        .instrs
        .iter()
        .any(|i| matches!(i, Instr::Conv2dGradFilter { .. }));
    assert!(
        has_grad_input,
        "conv2d backward should emit Conv2dGradInput"
    );
    assert!(
        has_grad_filter,
        "conv2d backward should emit Conv2dGradFilter"
    );
}

#[test]
fn grad_of_conv2d_dynamic_shape_fails_loud() {
    use libmind::types::ConvPadding;

    // A symbolic spatial dim means static_shape4 can't resolve the input shape.
    // Conv2d backward must then fail loud (UnsupportedShape) rather than emit a
    // gradient against a guessed shape — the wedge forbids silent-wrong training.
    let mut ir = IRModule::new();
    let input = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        input,
        DType::F32,
        vec![
            ShapeDim::Known(1),
            ShapeDim::Sym("h"),
            ShapeDim::Known(8),
            ShapeDim::Known(3),
        ],
        None,
    ));
    let filter = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        filter,
        DType::F32,
        vec![
            ShapeDim::Known(3),
            ShapeDim::Known(3),
            ShapeDim::Known(3),
            ShapeDim::Known(16),
        ],
        None,
    ));
    let y = ir.fresh();
    ir.instrs.push(Instr::Conv2d {
        dst: y,
        input,
        filter,
        stride_h: 1,
        stride_w: 1,
        padding: ConvPadding::Same,
    });
    ir.instrs.push(Instr::Output(y));

    let err = differentiate_function(&ir, "main").unwrap_err();
    let msg = format!("{err}");
    assert!(
        msg.contains("shape") && msg.contains("statically known"),
        "expected an UnsupportedShape error for a dynamic conv2d input, got: {msg}"
    );
}

#[test]
fn grad_of_bilinear() {
    let mut ir = IRModule::new();
    let x = scalar_tensor(&mut ir);
    let y = scalar_tensor(&mut ir);
    let xy = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: xy,
        op: BinOp::Mul,
        lhs: x,
        rhs: y,
    });
    let sum = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: sum,
        op: BinOp::Add,
        lhs: xy,
        rhs: y,
    });
    ir.instrs.push(Instr::Output(sum));

    let result = differentiate_function(&ir, "main").expect("gradients");
    assert_deterministic(&ir);

    // dy should accumulate contributions from both paths.
    let dy = result.gradients.get(&y).expect("gradient for y");
    let mut seen_add = false;
    for instr in &result.gradient_module.instrs {
        if let Instr::BinOp {
            dst,
            op: BinOp::Add,
            ..
        } = instr
        {
            if dst == dy {
                seen_add = true;
            }
        }
    }
    assert!(seen_add, "expected additive accumulation for dy");
}

#[test]
fn matmul_rule_applied() {
    let mut ir = IRModule::new();
    let a = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        a,
        DType::F32,
        vec![ShapeDim::Known(2), ShapeDim::Known(2)],
        None,
    ));
    let b = ir.fresh();
    ir.instrs.push(Instr::ConstTensor(
        b,
        DType::F32,
        vec![ShapeDim::Known(2), ShapeDim::Known(2)],
        None,
    ));
    let out = ir.fresh();
    ir.instrs.push(Instr::MatMul { dst: out, a, b });
    ir.instrs.push(Instr::Output(out));

    let result = differentiate_function(&ir, "main").expect("gradients");
    assert_deterministic(&ir);

    let gradients: BTreeMap<_, _> = result.gradients.clone();
    assert!(gradients.contains_key(&a));
    assert!(gradients.contains_key(&b));
    // Expect at least one transpose in the gradient IR for matmul.
    assert!(
        result
            .gradient_module
            .instrs
            .iter()
            .any(|instr| matches!(instr, Instr::Transpose { .. }))
    );
}

#[test]
fn multiple_outputs_differentiate_final() {
    // Script-mode programs export every top-level binding as an Output, so a
    // single-result program compiles to multiple Output instructions. The
    // engine differentiates w.r.t. the function's RESULT — the final Output —
    // and treats earlier outputs as auxiliary exports. Here `a` is an exported
    // intermediate and `sum = a + b` is the result, so the backward pass still
    // reaches both leaves (d(sum)/da == d(sum)/db == 1).
    let mut ir = IRModule::new();
    let a = scalar_const(&mut ir, 2);
    let b = scalar_const(&mut ir, 3);
    let sum = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: sum,
        op: BinOp::Add,
        lhs: a,
        rhs: b,
    });
    ir.instrs.push(Instr::Output(a)); // auxiliary exported binding
    ir.instrs.push(Instr::Output(sum)); // the function result

    let result =
        differentiate_function(&ir, "main").expect("multiple outputs differentiate the final");
    assert!(result.gradients.contains_key(&a));
    assert!(result.gradients.contains_key(&b));
}

#[test]
fn unsupported_modulo_errors() {
    // Division is now differentiable (quotient rule); modulo remains
    // non-differentiable and must fail loud rather than emit a silent-wrong
    // (or zero) gradient — the wedge forbids silently-wrong training.
    let mut ir = IRModule::new();
    let x = scalar_const(&mut ir, 4);
    let y = scalar_const(&mut ir, 2);
    let dst = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst,
        op: BinOp::Mod,
        lhs: x,
        rhs: y,
    });
    ir.instrs.push(Instr::Output(dst));

    let err = differentiate_function(&ir, "main").unwrap_err();
    assert!(format!("{}", err).contains("unsupported"));
}

#[test]
fn float_and_dense_inputs_have_a_gradient() {
    // Both are inputs like an integer or a filled tensor: x * x has a gradient.
    let one = 1.0f32.to_bits() as u64;
    let dense = |dst| Instr::ConstDenseTensor {
        dst,
        dtype: DType::F32,
        shape: vec![ShapeDim::Known(2)],
        data: vec![one, one],
    };
    for input in [&|id| Instr::ConstF64(id, 2.0), &dense as &dyn Fn(_) -> _] {
        let mut ir = IRModule::new();
        let (x, dst) = (ir.fresh(), ir.fresh());
        let (op, lhs, rhs) = (BinOp::Mul, x, x);
        ir.instrs.push(input(x));
        ir.instrs.push(Instr::BinOp { dst, op, lhs, rhs });
        ir.instrs.push(Instr::Output(dst));
        let result = differentiate_function(&ir, "main").expect("gradients");
        assert!(result.gradients.contains_key(&x), "{result}");
    }
}

#[test]
fn an_instruction_that_does_not_fit_its_operand_is_refused() {
    let mut ir = IRModule::new();
    let (src, dst) = (ir.fresh(), ir.fresh());
    let shape = vec![ShapeDim::Known(2), ShapeDim::Known(2)];
    let perm = vec![0, 0];
    ir.instrs
        .push(Instr::ConstTensor(src, DType::F32, shape, None));
    ir.instrs.push(Instr::Transpose { dst, src, perm });
    ir.instrs.push(Instr::Output(dst));
    let err = differentiate_function(&ir, "main").unwrap_err();
    assert!(err.to_string().contains("shape"), "{err}");
}
