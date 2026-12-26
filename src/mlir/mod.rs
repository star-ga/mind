// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the “License”);
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an “AS IS” BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Part of the MIND project (Machine Intelligence Native Design).

//! MLIR lowering pipeline for the public MIND IR.
//!
//! The lowering stage is intentionally textual and deterministic to
//! support debugging, demos, and future backend integration without
//! pulling in private runtime crates. The entry points are
//! [`lower_ir_to_mlir`] and [`compile_ir_to_mlir_text`].

/// Cache-blocking knobs for the fused Q16.16 GEMM macro-kernel (autotuner
/// surface). Public so a sweep harness can read/override the chosen point.
pub mod gemm_tuning;

pub mod const_globals;
mod lowering;
#[cfg(feature = "mlir-build")]
mod negative_zeros;
pub mod nobuiltin;
#[cfg(feature = "std-surface")]
mod region_records;
#[cfg(feature = "mlir-build")]
pub mod staged_opt;
#[cfg(feature = "std-surface")]
pub(crate) mod str_globals;
#[cfg(feature = "std-surface")]
mod str_records;
pub(crate) mod symbol_refs;
#[cfg(feature = "mlir-build")]
mod value_copies;

#[cfg(feature = "ffi-c-user")]
pub mod c_export;

/// What a lowered module becomes. It decides whether `@main` is emitted, and
/// whether a host can call the functions and see the bits of their results.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// A module with its entry: a shared library, an object, or text.
    Entry,
    /// A module that is linked beside an entry: it has no `@main`.
    Library,
    /// The entry module of an executable: nothing outside calls its functions.
    Executable,
}

impl Unit {
    /// The kind of a module that is the entry or not, of an executable or not.
    pub fn of(entry: bool, executable: bool) -> Self {
        match (entry, executable) {
            (false, _) => Unit::Library,
            (true, true) => Unit::Executable,
            (true, false) => Unit::Entry,
        }
    }
}

impl From<bool> for Unit {
    /// `true` leaves the module entry out.
    fn from(suppress_module_entry: bool) -> Self {
        match suppress_module_entry {
            true => Unit::Library,
            false => Unit::Entry,
        }
    }
}

pub use lowering::{
    MlirLowerError, MlirModule, compile_ir_to_mlir_text, lower_ir_to_mlir,
    lower_ir_to_mlir_with_entry,
};

/// Append `arith.constant`, `tensor.empty` and `linalg.fill`. Return the filled SSA name.
///
/// `linalg.matmul` and `linalg.conv_2d_nhwc_hwcf` add each product into the output
/// element. `tensor.empty` does not write 0, so the caller passes the filled name as `outs`.
///
/// The size of a symbolic dimension is the one of the operand dimension that `of` gives.
fn zeroed_empty<'a>(
    body: &mut String,
    id: usize,
    (dtype, shape): (&crate::types::DType, &[crate::types::ShapeDim]),
    tensor_ty: &str,
    of: impl Fn(usize) -> crate::eval::mlir_dynamic::SizeOf<'a>,
) -> String {
    use crate::types::DType;
    use std::fmt::Write;
    let elem = dtype.as_str();
    let zero_lit = match dtype {
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 => "0.0",
        _ => "0",
    };
    writeln!(body, "    %z{id} = arith.constant {zero_lit} : {elem}")
        .expect("write to string cannot fail");
    crate::eval::mlir_dynamic::empty(body, &format!("%tmp{id}"), shape, tensor_ty, of);
    writeln!(
        body,
        "    %acc{id} = linalg.fill ins(%z{id} : {elem}) \
         outs(%tmp{id} : {tensor_ty}) -> {tensor_ty}"
    )
    .expect("write to string cannot fail");
    format!("%acc{id}")
}
