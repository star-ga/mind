// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The text of a float constant in emitted MLIR. Pure functions of the value and the type.

use crate::types::DType;

pub(super) fn format_fill(fill: Option<f64>, dtype: &DType) -> Result<String, String> {
    // `F64` keeps a fractional fill (the integer arm once truncated it: wrong value).
    // Q16.16 fills lower as dense Q(x) constants (spec 3.3); an inexact integer fill refuses.
    Ok(match (fill, dtype) {
        (_, DType::Q16) => return Err("Q16Unsupported: scalar Q16.16 tensor fill".into()),
        (Some(v), DType::F64 | DType::F32 | DType::F16 | DType::BF16) => float_text(v, dtype),
        (Some(v), _) if crate::opt::fold::exact_int_fill(v, dtype) => (v as i64).to_string(),
        (Some(v), _) => return Err(format!("InexactIntegerFill: {v} for {}", dtype.as_str())),
        (None, DType::F64 | DType::F32 | DType::F16 | DType::BF16) => "0.0".to_string(),
        (None, _) => "0".to_string(),
    })
}

/// Render one element of a dense tensor literal from its stored `u64` bit
/// pattern (see `Instr::ConstDenseTensor` in `src/ir/mod.rs`), deterministically
/// and round-trip-exact for the dtype: f32 from its low-32 bits, f64 from all 64,
/// i32 as two's-complement (sign-extended from the low 32), i64 as-is, Q16.16
/// stored as i32. No fast-math, no locale — a pure bits→text function.
pub(super) fn render_dense_elem(bits: u64, dtype: &DType) -> String {
    match dtype {
        DType::F32 | DType::F16 | DType::BF16 => {
            float_text(f32::from_bits(bits as u32) as f64, dtype)
        }
        DType::F64 => float_text(f64::from_bits(bits), dtype),
        DType::I32 | DType::Q16 => (((bits as u32) as i32) as i64).to_string(),
        DType::I64 => (bits as i64).to_string(),
    }
}

/// A constant of element type `dtype`. A NaN has one form, the canonical bits
/// of its type: a decoded module can carry any payload. An infinite value is
/// written by its bits: the back end reads no other text of it.
pub(super) fn float_text(n: f64, dtype: &DType) -> String {
    if n.is_nan() {
        return match dtype {
            DType::F16 => "0x7E00",
            DType::BF16 => "0x7FC0",
            DType::F32 => "0x7FC00000",
            _ => "0x7FF8000000000000",
        }
        .to_string();
    }
    if n.is_infinite() {
        let (positive, negative) = match dtype {
            DType::F16 => ("0x7C00", "0xFC00"),
            DType::BF16 => ("0x7F80", "0xFF80"),
            DType::F32 => ("0x7F800000", "0xFF800000"),
            _ => ("0x7FF0000000000000", "0xFFF0000000000000"),
        };
        return if n > 0.0 { positive } else { negative }.to_string();
    }
    // Issue #231: an integer-valued finite f64 (e.g. 5.0) is printed WITH a decimal
    // point (via `{:.1}`) so it never reads as an int; every OTHER value — including
    // sub-EPSILON magnitudes (1e-16) and subnormals — uses Rust's shortest-round-trip
    // Display, which reproduces the exact IEEE-754 bits. The old
    // `(n.fract()).abs() < f64::EPSILON` test misclassified any |v| < f64::EPSILON as
    // integer-valued and destroyed it to `0.0` (silent-miscompile).
    if n.fract() == 0.0 {
        format!("{:.1}", n)
    } else {
        n.to_string()
    }
}
