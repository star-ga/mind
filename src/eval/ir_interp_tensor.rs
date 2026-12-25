//! Tensor-with-scalar and tensor-with-tensor binary ops of the IR interpreter preview. Moved verbatim out of `ir_interp.rs`: a pure move, no change of behavior.

use super::*;

pub(super) fn tensor_scalar(op: BinOp, tensor: TensorVal, scalar: f64, tensor_left: bool) -> Value {
    let dtype = tensor.dtype;
    let shape = tensor.shape;
    let fill = tensor.fill.map(|f| match op {
        BinOp::Add => f + scalar,
        BinOp::Sub => {
            if tensor_left {
                f - scalar
            } else {
                scalar - f
            }
        }
        BinOp::Mul => f * scalar,
        BinOp::Div => {
            if tensor_left {
                f / scalar
            } else {
                scalar / f
            }
        }
        BinOp::Mod => {
            if tensor_left {
                f % scalar
            } else {
                scalar % f
            }
        }
        BinOp::Lt => {
            if (tensor_left && f < scalar) || (!tensor_left && scalar < f) {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Le => {
            if (tensor_left && f <= scalar) || (!tensor_left && scalar <= f) {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Gt => {
            if (tensor_left && f > scalar) || (!tensor_left && scalar > f) {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Ge => {
            if (tensor_left && f >= scalar) || (!tensor_left && scalar >= f) {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Eq => {
            if f == scalar {
                1.0
            } else {
                0.0
            }
        }
        BinOp::Ne => {
            if f != scalar {
                1.0
            } else {
                0.0
            }
        }
        // Bitwise ops on tensors: fall through to 0.0 (not meaningful for
        // floating-point data; gated so default build is byte-identical).
        #[cfg(feature = "std-surface")]
        BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => 0.0,
    });
    Value::Tensor(TensorVal::new(dtype, shape, fill))
}

pub(super) fn tensor_tensor(op: BinOp, a: TensorVal, b: TensorVal) -> Result<Value, EvalError> {
    let dtype = a.dtype;
    let shape = a.shape;
    let fill = match (a.fill, b.fill) {
        (Some(x), Some(y)) => Some(match op {
            BinOp::Add => x + y,
            BinOp::Sub => x - y,
            BinOp::Mul => x * y,
            BinOp::Div => int_div::fill(x, y, &dtype)?,
            BinOp::Mod => x % y,
            BinOp::Lt => {
                if x < y {
                    1.0
                } else {
                    0.0
                }
            }
            BinOp::Le => {
                if x <= y {
                    1.0
                } else {
                    0.0
                }
            }
            BinOp::Gt => {
                if x > y {
                    1.0
                } else {
                    0.0
                }
            }
            BinOp::Ge => {
                if x >= y {
                    1.0
                } else {
                    0.0
                }
            }
            BinOp::Eq => {
                if x == y {
                    1.0
                } else {
                    0.0
                }
            }
            BinOp::Ne => {
                if x != y {
                    1.0
                } else {
                    0.0
                }
            }
            // Bitwise ops not meaningful on floating-point tensors.
            #[cfg(feature = "std-surface")]
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor | BinOp::Shl | BinOp::Shr => 0.0,
        }),
        _ => None,
    };
    Ok(Value::Tensor(TensorVal::new(dtype, shape, fill)))
}
