// Audit coverage tests for the IR verifier (C1: SSA verification, conv2d stride/axis validation).
// Added 2026-02-17 per consensus gap analysis.

use libmind::ir::{BinOp, IRModule, Instr, IrVerifyError, ValueId, verify_module};
use libmind::types::ConvPadding;

fn scalar_const(ir: &mut IRModule, value: i64) -> ValueId {
    let id = ir.fresh();
    ir.instrs.push(Instr::ConstI64(id, value));
    id
}

// --- Conv2d stride validation ---

#[test]
fn conv2d_valid_strides_pass_verification() {
    let mut m = IRModule::new();
    let input = scalar_const(&mut m, 0);
    let filter = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Conv2d {
        dst,
        input,
        filter,
        stride_h: 1,
        stride_w: 1,
        padding: ConvPadding::Valid,
    });
    m.instrs.push(Instr::Output(dst));
    assert!(verify_module(&m).is_ok());
}

#[test]
fn conv2d_stride_h_zero_rejected() {
    let mut m = IRModule::new();
    let input = scalar_const(&mut m, 0);
    let filter = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Conv2d {
        dst,
        input,
        filter,
        stride_h: 0,
        stride_w: 1,
        padding: ConvPadding::Valid,
    });
    m.instrs.push(Instr::Output(dst));
    let err = verify_module(&m).unwrap_err();
    assert!(
        matches!(err, IrVerifyError::InvalidOperand { message, .. } if message.contains("strides must be positive"))
    );
}

#[test]
fn conv2d_stride_w_zero_rejected() {
    let mut m = IRModule::new();
    let input = scalar_const(&mut m, 0);
    let filter = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Conv2d {
        dst,
        input,
        filter,
        stride_h: 2,
        stride_w: 0,
        padding: ConvPadding::Valid,
    });
    m.instrs.push(Instr::Output(dst));
    let err = verify_module(&m).unwrap_err();
    assert!(
        matches!(err, IrVerifyError::InvalidOperand { message, .. } if message.contains("strides must be positive"))
    );
}

#[test]
fn conv2d_grad_input_stride_zero_rejected() {
    let mut m = IRModule::new();
    let dy = scalar_const(&mut m, 0);
    let filter = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Conv2dGradInput {
        dst,
        dy,
        filter,
        input_shape: [1, 4, 4, 1],
        stride_h: 0,
        stride_w: 1,
        padding: ConvPadding::Valid,
    });
    m.instrs.push(Instr::Output(dst));
    let err = verify_module(&m).unwrap_err();
    assert!(
        matches!(err, IrVerifyError::InvalidOperand { message, .. } if message.contains("conv2d_grad_input"))
    );
}

#[test]
fn conv2d_grad_filter_stride_zero_rejected() {
    let mut m = IRModule::new();
    let input = scalar_const(&mut m, 0);
    let dy = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Conv2dGradFilter {
        dst,
        input,
        dy,
        filter_shape: [3, 3, 1, 1],
        stride_h: 1,
        stride_w: 0,
        padding: ConvPadding::Valid,
    });
    m.instrs.push(Instr::Output(dst));
    let err = verify_module(&m).unwrap_err();
    assert!(
        matches!(err, IrVerifyError::InvalidOperand { message, .. } if message.contains("conv2d_grad_filter"))
    );
}

// --- Reduction axes: a negative one counts from the last axis, as in the language ---

#[test]
fn sum_axis_that_counts_from_the_end_passes() {
    let mut m = IRModule::new();
    let src = scalar_const(&mut m, 42);
    let dst = m.fresh();
    m.instrs.push(Instr::Sum {
        dst,
        src,
        axes: vec![-1],
        keepdims: false,
    });
    m.instrs.push(Instr::Output(dst));
    assert!(verify_module(&m).is_ok());
}

#[test]
fn mean_axis_that_counts_from_the_end_passes() {
    let mut m = IRModule::new();
    let src = scalar_const(&mut m, 42);
    let dst = m.fresh();
    m.instrs.push(Instr::Mean {
        dst,
        src,
        axes: vec![0, -2],
        keepdims: false,
    });
    m.instrs.push(Instr::Output(dst));
    assert!(verify_module(&m).is_ok());
}

#[test]
fn sum_valid_axes_pass() {
    let mut m = IRModule::new();
    let src = scalar_const(&mut m, 42);
    let dst = m.fresh();
    m.instrs.push(Instr::Sum {
        dst,
        src,
        axes: vec![0, 1],
        keepdims: false,
    });
    m.instrs.push(Instr::Output(dst));
    assert!(verify_module(&m).is_ok());
}

// --- Gather axis validation ---

#[test]
fn gather_negative_axis_rejected() {
    let mut m = IRModule::new();
    let src = scalar_const(&mut m, 0);
    let indices = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Gather {
        dst,
        src,
        indices,
        axis: -1,
    });
    m.instrs.push(Instr::Output(dst));
    let err = verify_module(&m).unwrap_err();
    assert!(
        matches!(err, IrVerifyError::InvalidOperand { message, .. } if message.contains("non-negative"))
    );
}

#[test]
fn gather_valid_axis_pass() {
    let mut m = IRModule::new();
    let src = scalar_const(&mut m, 0);
    let indices = scalar_const(&mut m, 0);
    let dst = m.fresh();
    m.instrs.push(Instr::Gather {
        dst,
        src,
        indices,
        axis: 0,
    });
    m.instrs.push(Instr::Output(dst));
    assert!(verify_module(&m).is_ok());
}

// --- FnDef body scope validation ---

#[test]
fn fndef_body_use_before_def_rejected() {
    let mut m = IRModule::new();
    let phantom = ValueId(99);
    let body_dst = ValueId(100);
    // Body references phantom (99) which is not defined inside the body
    m.instrs.push(Instr::FnDef {
        name: "test_fn".to_string(),
        params: vec![],
        ret_id: None,
        reap_threshold: None,
        #[cfg(feature = "std-surface")]
        value_types: std::collections::BTreeMap::new(),
        body: vec![Instr::BinOp {
            dst: body_dst,
            op: BinOp::Add,
            lhs: phantom, // not defined in body
            rhs: phantom,
        }],

        semantic_types: None,
    });
    // Need output for the module
    let out = scalar_const(&mut m, 0);
    m.instrs.push(Instr::Output(out));
    let err = verify_module(&m).unwrap_err();
    assert!(matches!(err, IrVerifyError::UseBeforeDefinition { .. }));
}

#[test]
fn fndef_body_with_valid_defs_passes() {
    let mut m = IRModule::new();
    let body_a = ValueId(50);
    let body_b = ValueId(51);
    let body_sum = ValueId(52);
    m.instrs.push(Instr::FnDef {
        name: "valid_fn".to_string(),
        params: vec![("x".to_string(), body_a)],
        ret_id: None,
        reap_threshold: None,
        #[cfg(feature = "std-surface")]
        value_types: std::collections::BTreeMap::new(),
        body: vec![
            Instr::ConstI64(body_a, 1),
            Instr::ConstI64(body_b, 2),
            Instr::BinOp {
                dst: body_sum,
                op: BinOp::Add,
                lhs: body_a,
                rhs: body_b,
            },
        ],

        semantic_types: None,
    });
    let out = scalar_const(&mut m, 0);
    m.instrs.push(Instr::Output(out));
    assert!(verify_module(&m).is_ok());
}

// --- Duplicate definition ---

#[test]
fn duplicate_definition_rejected() {
    let mut m = IRModule::new();
    let id = m.fresh();
    m.instrs.push(Instr::ConstI64(id, 1));
    m.instrs.push(Instr::ConstI64(id, 2)); // duplicate
    m.instrs.push(Instr::Output(id));
    let err = verify_module(&m).unwrap_err();
    assert!(matches!(err, IrVerifyError::DuplicateDefinition(_)));
}

// --- Conv2d with undefined operands ---

#[test]
fn conv2d_undefined_input_rejected() {
    let mut m = IRModule::new();
    let filter = scalar_const(&mut m, 0);
    let phantom = ValueId(99);
    let dst = m.fresh();
    m.instrs.push(Instr::Conv2d {
        dst,
        input: phantom,
        filter,
        stride_h: 1,
        stride_w: 1,
        padding: ConvPadding::Valid,
    });
    m.instrs.push(Instr::Output(dst));
    let err = verify_module(&m).unwrap_err();
    assert!(matches!(
        err,
        IrVerifyError::UseBeforeDefinition { value, .. } if value == phantom
    ));
}

// --- The same rules inside a function, and for a module with no Output ---

/// `mindc verify` over the artifact with these bytes: exit status and all text.
#[cfg(feature = "std-surface")]
fn verify_bytes(name: &str, hex: &str) -> (Option<i32>, String) {
    let bytes: Vec<u8> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex"))
        .collect();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join(name);
    std::fs::write(&path, bytes).expect("write artifact");
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_mindc"))
        .arg("verify")
        .arg(&path)
        .output()
        .expect("spawn mindc verify");
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.code(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

#[cfg(feature = "std-surface")]
#[test]
fn a_module_with_no_output_keeps_every_other_rule() {
    let rows = [
        (
            "dense_count",
            "4d49433302001400012a000001000400000000",
            "shape element count 4 != data length 0",
        ),
        (
            "row_of_no_value",
            "4d494333030014000101000200000001050101",
            "names a value not defined in its owning scope",
        ),
        (
            "row_of_no_value_in_a_function",
            "4d494333030101661400011500000000010100020105010100000000",
            "names a value not defined in its owning scope",
        ),
    ];
    for (name, hex, reason) in rows {
        let (code, text) = verify_bytes(name, hex);
        assert_eq!(code, Some(1), "{name}: {text}");
        assert!(text.contains(reason), "{name}: {text}");
    }
    // Control: a function alone, with no fault, has no Output and passes.
    let (code, text) = verify_bytes(
        "sum_in_a_function",
        "4d49433302010166140003150000000002010002050100020001000100021300000000",
    );
    assert_eq!(code, Some(0), "{text}");
}

#[cfg(feature = "std-surface")]
#[test]
fn stride_and_gather_axis_rules_hold_inside_a_function() {
    let rows = [
        (
            "gather_axis",
            "4d4943330201016614000315000000000201000212010000010100021300000000",
            "instruction 1: axis must be non-negative",
        ),
        (
            "conv_height",
            "4d494333020101661400031500000000020100020d0100000001000100021300000000",
            "instruction 1: conv2d strides must be positive",
        ),
        (
            "conv_width",
            "4d494333020101661400031500000000020100020d0100000100000100021300000000",
            "instruction 1: conv2d strides must be positive",
        ),
        (
            "conv_grad_input",
            "4d494333020101661400031500000000020100020e010000010101010001000100021300000000",
            "instruction 1: conv2d_grad_input strides must be positive",
        ),
        (
            "conv_grad_filter",
            "4d494333020101661400031500000000020100020f010000010101010100000100021300000000",
            "instruction 1: conv2d_grad_filter strides must be positive",
        ),
    ];
    for (name, hex, reason) in rows {
        let (code, text) = verify_bytes(name, hex);
        assert_eq!(code, Some(1), "{name}: {text}");
        assert!(text.contains(reason), "{name}: {text}");
    }
}

/// A program that names an axis from the end builds and verifies, at the top level and
/// in a function.
#[cfg(feature = "std-surface")]
#[test]
fn a_program_that_names_an_axis_from_the_end_verifies() {
    let programs = [
        (
            "function",
            "fn f(x: tensor<f32[2,3]>) -> tensor<f32[2]> {\n    return tensor.sum(x, axes=[-1]);\n}\n",
        ),
        (
            "top",
            "let x: tensor<f32[2,3]> = 0;\ntensor.sum(x, axes=[-1])\n",
        ),
        (
            "mean",
            "let x: tensor<f32[2,3]> = 0;\ntensor.mean(x, axes=[-2])\n",
        ),
    ];
    for (name, source) in programs {
        let dir = tempfile::tempdir().expect("tempdir");
        let (src, art) = (dir.path().join("p.mind"), dir.path().join("p.mic3"));
        std::fs::write(&src, source).expect("write source");
        let mindc = || std::process::Command::new(env!("CARGO_BIN_EXE_mindc"));
        let built = mindc()
            .arg(&src)
            .arg("--emit-mic3")
            .arg(&art)
            .output()
            .expect("spawn mindc");
        assert!(built.status.success(), "{name}: {built:?}");
        let checked = mindc().arg("verify").arg(&art).output().expect("verify");
        assert!(checked.status.success(), "{name}: {checked:?}");
    }
}
