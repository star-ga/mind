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

use std::collections::HashMap;
use std::fmt::Write;

use super::mlir_dynamic::{self, SizeOf};
use super::sum_order::{Term, sum_in_order};
use crate::ir::BinOp;

use crate::ir::IRModule;

use crate::ir::IndexSpec;

use crate::ir::Instr;

use crate::ir::SliceSpec;

use crate::ir::ValueId;

use crate::types::ConvPadding;
use crate::types::DType;
use crate::types::ShapeDim;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlirEmitMode {
    Plain,
    Executable,
}

#[derive(Debug, Clone)]
pub struct MlirEmitOptions {
    pub lower_preset: Option<String>,
    pub mode: MlirEmitMode,
}

impl Default for MlirEmitOptions {
    fn default() -> Self {
        Self {
            lower_preset: None,
            mode: MlirEmitMode::Plain,
        }
    }
}

#[derive(Clone, Debug)]
struct TensorInfo {
    dtype: DType,
    shape: Vec<ShapeDim>,
}

struct MlirEmitter {
    out: String,
    next_tmp: usize,
    tensors: HashMap<ValueId, TensorInfo>,
    outputs: Vec<ValueId>,
    need_print_i64: bool,
    need_print_newline: bool,
}

impl MlirEmitter {
    fn new() -> Self {
        Self {
            out: String::new(),
            next_tmp: 0,
            tensors: HashMap::new(),
            outputs: Vec::new(),
            need_print_i64: false,
            need_print_newline: false,
        }
    }

    fn finish(self) -> String {
        self.out
    }

    fn write_line(&mut self, line: &str) {
        writeln!(&mut self.out, "{line}").unwrap();
    }

    fn write_fmt(&mut self, args: std::fmt::Arguments<'_>) {
        self.out.write_fmt(args).unwrap();
    }

    fn tmp(&mut self) -> String {
        let name = format!("%tmp{}", self.next_tmp);
        self.next_tmp += 1;
        name
    }

    fn record_tensor(&mut self, id: ValueId, dtype: DType, shape: Vec<ShapeDim>) {
        self.tensors.insert(id, TensorInfo { dtype, shape });
    }

    fn tensor_info(&self, id: &ValueId) -> Option<&TensorInfo> {
        self.tensors.get(id)
    }

    fn record_output(&mut self, id: ValueId) {
        self.outputs.push(id);
    }

    fn emit_executable_prints(&mut self) {
        let mut printed_any = false;
        for value in self.outputs.clone() {
            if self.tensors.contains_key(&value) {
                continue;
            }
            self.write_fmt(format_args!(
                "    func.call @printI64(%{}) : (i64) -> ()\n",
                value.0
            ));
            self.need_print_i64 = true;
            printed_any = true;
        }
        if printed_any {
            self.write_line("    func.call @printNewline() : () -> ()");
            self.need_print_newline = true;
        }
    }

    fn emit_executable_helpers(&mut self) {
        if self.need_print_i64 {
            self.write_line("  func.func private @printI64(i64)");
        }
        if self.need_print_newline {
            self.write_line("  func.func private @printNewline()");
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MlirLowerPreset {
    #[default]
    None,
    Core,
    ArithLinalg,
    CpuDemo,
    JitCpu,
    GpuDefault,
}

impl MlirLowerPreset {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "none" => Some(Self::None),
            "core" => Some(Self::Core),
            "arith-linalg" => Some(Self::ArithLinalg),
            "cpu-demo" => Some(Self::CpuDemo),
            "jit-cpu" => Some(Self::JitCpu),
            "gpu-default" => Some(Self::GpuDefault),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Core => "core",
            Self::ArithLinalg => "arith-linalg",
            Self::CpuDemo => "cpu-demo",
            Self::JitCpu => "jit-cpu",
            Self::GpuDefault => "gpu-default",
        }
    }
}

impl std::str::FromStr for MlirLowerPreset {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        MlirLowerPreset::parse(s).ok_or(())
    }
}

/// Apply purely textual rewrites to the emitted MLIR for "lowering".
pub fn apply_textual_lowering(mlir: String, preset: MlirLowerPreset) -> String {
    match preset {
        MlirLowerPreset::None
        | MlirLowerPreset::Core
        | MlirLowerPreset::ArithLinalg
        | MlirLowerPreset::CpuDemo
        | MlirLowerPreset::JitCpu
        | MlirLowerPreset::GpuDefault => mlir,
    }
}

pub fn apply_lowering(mlir: &str, preset: &str) -> Result<String, String> {
    if preset.is_empty() {
        return Ok(mlir.to_string());
    }
    let lowered = if let Some(preset) = MlirLowerPreset::parse(preset) {
        apply_textual_lowering(mlir.to_string(), preset)
    } else {
        return Err(format!("unknown MLIR lowering preset '{preset}'"));
    };
    Ok(lowered)
}

pub fn emit_mlir_with_opts(ir: &IRModule, opts: &MlirEmitOptions) -> String {
    let mut text = to_mlir_with_mode(ir, "main", opts.mode);
    if let Some(preset_name) = opts.lower_preset.as_deref() {
        if let Some(preset) = MlirLowerPreset::parse(preset_name) {
            text = apply_textual_lowering(text, preset);
        }
    }
    text
}

pub fn to_mlir_text(ir: &IRModule) -> String {
    to_mlir_with_mode(ir, "main", MlirEmitMode::Plain)
}

pub fn to_mlir(ir: &IRModule, entry: &str) -> String {
    to_mlir_with_mode(ir, entry, MlirEmitMode::Plain)
}

pub fn to_mlir_with_mode(ir: &IRModule, entry: &str, mode: MlirEmitMode) -> String {
    let mut emitter = MlirEmitter::new();

    emitter.write_line("module {");
    emitter.write_fmt(format_args!("  func.func @{}() -> () {{", entry));
    emitter.write_line("");

    for instr in &ir.instrs {
        emit_instr(&mut emitter, instr);
    }

    if matches!(mode, MlirEmitMode::Executable) {
        emitter.emit_executable_prints();
    }

    emitter.write_line("    return");
    emitter.write_line("  }");
    if matches!(mode, MlirEmitMode::Executable) {
        emitter.emit_executable_helpers();
    }
    emitter.write_line("}");

    emitter.finish()
}

fn emit_instr(emitter: &mut MlirEmitter, instr: &Instr) {
    match instr {
        Instr::ConstI64(id, n) => {
            emitter.write_fmt(format_args!("    %{} = arith.constant {} : i64\n", id.0, n));
        }
        Instr::ConstTensor(id, dtype, shape, fill) => {
            emit_const_tensor(emitter, *id, dtype, shape, *fill)
        }
        Instr::BinOp { dst, op, lhs, rhs } => emit_int_binop(emitter, *dst, *op, *lhs, *rhs),
        Instr::Sum {
            dst,
            src,
            axes,
            keepdims,
        } => emit_tensor_reduce(emitter, *dst, *src, axes, *keepdims, ReduceKind::Sum),
        Instr::Mean {
            dst,
            src,
            axes,
            keepdims,
        } => emit_tensor_reduce(emitter, *dst, *src, axes, *keepdims, ReduceKind::Mean),
        Instr::Relu { dst, src } => emit_tensor_relu(emitter, *dst, *src),
        Instr::ReluGrad { dst, grad, src } => emit_tensor_relu_grad(emitter, *dst, *grad, *src),
        Instr::Reshape {
            dst,
            src,
            new_shape,
        } => emit_tensor_reshape(emitter, *dst, *src, new_shape),
        Instr::ExpandDims { dst, src, axis } => emit_expand_dims(emitter, *dst, *src, *axis),
        Instr::Squeeze { dst, src, axes } => emit_squeeze(emitter, *dst, *src, axes),
        Instr::Transpose { dst, src, perm } => emit_transpose(emitter, *dst, *src, perm),
        Instr::Dot { dst, a, b } => emit_dot(emitter, *dst, *a, *b),
        Instr::MatMul { dst, a, b } => emit_matmul(emitter, *dst, *a, *b),
        Instr::Conv2d { .. } => {
            emitter.write_line("    // conv2d lowering is handled by the public MLIR pipeline");
        }
        Instr::Conv2dGradInput {
            dst,
            dy,
            filter,
            input_shape,
            stride_h,
            stride_w,
            padding,
        } => {
            emit_conv2d_grad_input(
                emitter,
                *dst,
                *dy,
                *filter,
                *input_shape,
                *stride_h,
                *stride_w,
                *padding,
            );
        }
        Instr::Conv2dGradFilter {
            dst,
            input,
            dy,
            filter_shape,
            stride_h,
            stride_w,
            padding,
        } => {
            emit_conv2d_grad_filter(
                emitter,
                *dst,
                *input,
                *dy,
                *filter_shape,
                *stride_h,
                *stride_w,
                *padding,
            );
        }
        Instr::Index { dst, src, indices } => emit_index(emitter, *dst, *src, indices),
        Instr::Slice { dst, src, dims } => emit_slice(emitter, *dst, *src, dims),
        Instr::Gather {
            dst,
            src,
            indices,
            axis,
        } => emit_gather(emitter, *dst, *src, *indices, *axis),
        Instr::Output(id) => {
            emitter.record_output(*id);
            emitter.write_fmt(format_args!("    // result: %{}\n", id.0));
        }
        _ => {}
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReduceKind {
    Sum,
    Mean,
}

fn emit_const_tensor(
    emitter: &mut MlirEmitter,
    id: ValueId,
    dtype: &DType,
    shape: &[ShapeDim],
    fill: Option<f64>,
) {
    let dtype_str = dtype_to_mlir(dtype);
    let tensor_ty = tensor_type(shape, dtype_str);
    let empty_name = emitter.tmp();
    let fill_name = emitter.tmp();
    let fill_value = format_fill(fill, dtype);

    emitter.write_fmt(format_args!(
        "    {} = tensor.empty() : {}\n",
        empty_name, tensor_ty
    ));
    emitter.write_fmt(format_args!(
        "    {} = arith.constant {} : {}\n",
        fill_name, fill_value, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "    %{} = linalg.fill ins({} : {}) outs({} : {}) -> {}\n",
        id.0, fill_name, dtype_str, empty_name, tensor_ty, tensor_ty
    ));

    emitter.record_tensor(id, dtype.clone(), shape.to_vec());
}

fn emit_int_binop(emitter: &mut MlirEmitter, dst: ValueId, op: BinOp, lhs: ValueId, rhs: ValueId) {
    let op_str = match op {
        BinOp::Add => "arith.addi",
        BinOp::Sub => "arith.subi",
        BinOp::Mul => "arith.muli",
        BinOp::Div => "arith.divsi",
        BinOp::Mod => "arith.remsi",
        BinOp::Lt => "arith.cmpi slt,",
        BinOp::Le => "arith.cmpi sle,",
        BinOp::Gt => "arith.cmpi sgt,",
        BinOp::Ge => "arith.cmpi sge,",
        BinOp::Eq => "arith.cmpi eq,",
        BinOp::Ne => "arith.cmpi ne,",
        // Phase 6.5 Stage 1a — bitwise ops.
        #[cfg(feature = "std-surface")]
        BinOp::BitAnd => "arith.andi",
        #[cfg(feature = "std-surface")]
        BinOp::BitOr => "arith.ori",
        #[cfg(feature = "std-surface")]
        BinOp::BitXor => "arith.xori",
        #[cfg(feature = "std-surface")]
        BinOp::Shl => "arith.shli",
        #[cfg(feature = "std-surface")]
        BinOp::Shr => "arith.shrsi",
    };
    emitter.write_fmt(format_args!(
        "    %{} = {} %{}, %{} : i64\n",
        dst.0, op_str, lhs.0, rhs.0
    ));
}

/// Elementwise ReLU (`max(x, 0)`) — shape-preserving `linalg.generic`, mirroring
/// the canonical pipeline emitter (`src/mlir/lowering.rs`): one `arith.maximumf`
/// (`maxsi` for ints) against a captured zero constant. A pure elementwise map,
/// so cross-substrate Q16.16 bit-identity is preserved.
fn emit_tensor_relu(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let dtype = src_info.dtype.clone();
    let dtype_str = dtype_to_mlir(&dtype);
    let ty = tensor_type(&src_info.shape, dtype_str);
    let (iters, id_map) = mlir_dynamic::parallel(src_info.shape.len());
    let (zero, max_op) = match dtype {
        DType::F32 | DType::F16 | DType::BF16 => ("0.0", "arith.maximumf"),
        _ => ("0", "arith.maxsi"),
    };
    let zname = emitter.tmp();
    let empty = emitter.tmp();
    let in_arg = emitter.tmp();
    let out_arg = emitter.tmp();
    let res = emitter.tmp();
    emitter.write_fmt(format_args!(
        "    {} = arith.constant {} : {}\n",
        zname, zero, dtype_str
    ));
    mlir_dynamic::empty(&mut emitter.out, &empty, &src_info.shape, &ty, |axis| {
        let (value, ty) = (src, ty.as_str());
        SizeOf(value, ty, axis)
    });
    emitter.write_fmt(format_args!(
        "    %{} = linalg.generic {{indexing_maps = [{id_map}, {id_map}], \
         iterator_types = [{iters}]}} ins(%{} : {ty}) outs({} : {ty}) {{\n",
        dst.0, src.0, empty
    ));
    emitter.write_fmt(format_args!(
        "    ^bb0({}: {}, {}: {}):\n",
        in_arg, dtype_str, out_arg, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "      {} = {} {}, {} : {}\n",
        res, max_op, in_arg, zname, dtype_str
    ));
    emitter.write_fmt(format_args!("      linalg.yield {} : {}\n", res, dtype_str));
    emitter.write_fmt(format_args!("    }} -> {}\n", ty));
    emitter.record_tensor(dst, dtype, src_info.shape.clone());
}

/// Backward ReLU: `dx = select(src > 0, grad, 0)`. Two-input shape-preserving
/// `linalg.generic` — a pure elementwise map (no reassociation), so Q16.16
/// cross-substrate bit-identity holds. `grad` and `src` share the same shape.
fn emit_tensor_relu_grad(emitter: &mut MlirEmitter, dst: ValueId, grad: ValueId, src: ValueId) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let dtype = src_info.dtype.clone();
    let dtype_str = dtype_to_mlir(&dtype);
    let ty = tensor_type(&src_info.shape, dtype_str);
    let (iters, id_map) = mlir_dynamic::parallel(src_info.shape.len());
    let (zero, cmp_op) = match dtype {
        DType::F32 | DType::F16 | DType::BF16 => ("0.0", "arith.cmpf \"ogt\","),
        _ => ("0", "arith.cmpi \"sgt\","),
    };
    let zname = emitter.tmp();
    let empty = emitter.tmp();
    let g_arg = emitter.tmp();
    let x_arg = emitter.tmp();
    let out_arg = emitter.tmp();
    let mask = emitter.tmp();
    let res = emitter.tmp();
    emitter.write_fmt(format_args!(
        "    {} = arith.constant {} : {}\n",
        zname, zero, dtype_str
    ));
    mlir_dynamic::empty(&mut emitter.out, &empty, &src_info.shape, &ty, |axis| {
        let (value, ty) = (src, ty.as_str());
        SizeOf(value, ty, axis)
    });
    emitter.write_fmt(format_args!(
        "    %{} = linalg.generic {{indexing_maps = [{id_map}, {id_map}, {id_map}], \
         iterator_types = [{iters}]}} ins(%{}, %{} : {ty}, {ty}) outs({} : {ty}) {{\n",
        dst.0, grad.0, src.0, empty
    ));
    emitter.write_fmt(format_args!(
        "    ^bb0({}: {}, {}: {}, {}: {}):\n",
        g_arg, dtype_str, x_arg, dtype_str, out_arg, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "      {} = {} {}, {} : {}\n",
        mask, cmp_op, x_arg, zname, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "      {} = arith.select {}, {}, {} : {}\n",
        res, mask, g_arg, zname, dtype_str
    ));
    emitter.write_fmt(format_args!("      linalg.yield {} : {}\n", res, dtype_str));
    emitter.write_fmt(format_args!("    }} -> {}\n", ty));
    emitter.record_tensor(dst, dtype, src_info.shape.clone());
}

fn emit_tensor_reduce(
    emitter: &mut MlirEmitter,
    dst: ValueId,
    src: ValueId,
    axes: &[i64],
    keepdims: bool,
    kind: ReduceKind,
) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let dtype = src_info.dtype.clone();
    // Empty axes means "reduce over ALL axes" (→ scalar), matching the
    // type-checker's `normalize_reduce_axes`. Without this, `a.sum()` /
    // `a.mean()` (which carry empty axes) would emit MLIR reducing nothing and
    // return the full tensor, contradicting the scalar result type.
    let axes_norm: Vec<usize> = if axes.is_empty() {
        (0..src_info.shape.len()).collect()
    } else {
        normalize_axes(axes, src_info.shape.len())
    };
    let out_shape = reduce_shape(&src_info.shape, &axes_norm, keepdims);

    // STRICT / bit-identical tier (RFC 0015 §3.1): for f32 / f64 tensor
    // `sum`/`mean` over a fully-static source shape under a size cap, emit a
    // PINNED canonical-order scalar fold — scalar `arith.addf` in the order of
    // the language, with NO `tensor.reduce`, NO `vector.reduction` and NO
    // fastmath/reassoc flag. A fixed order of scalar IEEE-754 adds is
    // round-to-nearest-even with no reassociation, so — exactly like the
    // `scalar_f64_chain` cross-substrate canary — the result is byte-identical
    // across x86 avx2 and ARM neon (CPU measured; GPU, TPU and NPU: one MIND program gives the same SHA-256 on CPU, GPU, TPU and NPU (published result, https://star.ga/research/naes-t1, as read on 1 December 2026)) AND run-to-run, moving float tensor
    // reductions off the tree-shaped (order-reordering, ~1e-4-tolerance) tier.
    //
    // Non-float dtypes stay on `tensor.reduce` (integer add is associative, so
    // any grouping is already bit-identical). Dynamic shapes and over-cap
    // tensors also fall back — they remain on the approximate float surface
    // (documented, not silently claimed strict).
    // upgrade: raise/replace the cap with a pinned sequential `scf.for` fold to
    // cover dynamic + arbitrarily-large float reductions without unrolling.
    const PINNED_FOLD_ELEM_CAP: usize = 4096;
    let static_dims: Option<Vec<usize>> = src_info
        .shape
        .iter()
        .map(|d| match d {
            ShapeDim::Known(n) => Some(*n),
            ShapeDim::Sym(_) => None,
        })
        .collect();
    if matches!(dtype, DType::F32 | DType::F64) {
        if let Some(dims) = static_dims {
            let total: usize = dims.iter().product();
            if (1..=PINNED_FOLD_ELEM_CAP).contains(&total) {
                emit_tensor_reduce_pinned(
                    emitter,
                    dst,
                    src,
                    &src_info.shape,
                    &dims,
                    &axes_norm,
                    &out_shape,
                    &dtype,
                    kind,
                );
                return;
            }
        }
    }

    // Determinism gate (determinism.md §4). We reach here for one of:
    //   (a) an f32 / f64 reduction that is DYNAMIC-shaped or OVER the pinned
    //       unroll cap, or
    //   (b) a non-float (integer) reduction of any size / shape.
    // A tree-shaped `tensor.reduce` over FLOAT is a REORDERING reduction — a
    // pass may reassociate the `arith.addf` chain, so the result is only
    // ~1e-4-tolerance equal, NOT bit-identical across substrates or run-to-run.
    // determinism.md §4 requires any such reordering reduction to be EXPLICITLY
    // labelled non-deterministic (the opt-in `fast` tier), so we must NOT take
    // it silently. FAIL LOUD by default — this matches the native lowering
    // (`src/mlir/lowering.rs::emit_tensor_reduce_pinned`, which refuses the same
    // dynamic / over-cap float case with `MlirLowerError::UnsupportedOp`), so
    // the interp and native backends AGREE: both refuse the non-deterministic
    // path unless the operator opts in. Integer add is associative, so any
    // grouping is already bit-identical — integer reductions stay on the tree
    // tier unconditionally and are never gated.
    // upgrade: the deferred deterministic tier for dynamic / over-cap float
    // reductions is a PINNED sequential `scf.for` fold (a fixed reduction order
    // without unrolling); until it lands, only the opt-in fast tier can lower
    // these.
    if matches!(dtype, DType::F32 | DType::F64) && !float_reduce_fast_optin() {
        panic!(
            "non-deterministic f32/f64 tensor reduction refused: the reduction is \
             dynamic-shaped or exceeds the pinned-fold element cap ({cap}), and the \
             fallback tree-shaped `tensor.reduce` REORDERS float additions (~1e-4 \
             tolerance, NOT bit-identical — determinism.md \u{00A7}4). The interp \
             backend refuses this by default so it agrees with the native lowering \
             (which fails with UnsupportedOp on the same case). Deterministic upgrade \
             path: a pinned sequential `scf.for` fold (deferred). To take the \
             explicitly-non-deterministic fast tier, set MIND_FLOAT_REDUCE_FAST=1.",
            cap = PINNED_FOLD_ELEM_CAP
        );
    }

    emit_tensor_reduce_treeshaped(
        emitter,
        dst,
        src,
        &src_info.shape,
        &axes_norm,
        &out_shape,
        &dtype,
        kind,
    );
}

/// Explicit opt-in to the FAST, non-deterministic float-reduction tier
/// (determinism.md §4 `fast` mode). OFF by default: a dynamic / over-cap f32 or
/// f64 tensor reduction fails loud so the interp backend agrees with the native
/// lowering — both refuse the reordering (`tensor.reduce`) float path unless the
/// operator knowingly opts in. `MIND_FLOAT_REDUCE_FAST=1` (or `true`) enables it.
/// This is a stopgap for the not-yet-plumbed source-level `mode = "fast"` toggle;
/// it only ever RELAXES float determinism when set, and never affects the strict
/// pinned-fold path or integer reductions.
fn float_reduce_fast_optin() -> bool {
    std::env::var("MIND_FLOAT_REDUCE_FAST")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// PINNED canonical-order scalar fold for f32/f64 tensor `sum`/`mean` — the
/// strict / cross-substrate-bit-identical tier. Fully unrolls the reduction
/// into scalar `arith.addf` in the order of the language (`sum_in_order`: 8
/// lanes, their fold, the rest), never a `tensor.reduce` / `vector.reduction`,
/// so no pass can reassociate or width-tile it, then rebuilds the result with
/// `tensor.from_elements`. Output elements are produced in row-major order over
/// the kept axes, which is exactly the order `tensor.from_elements` expects for
/// `out_ty` (size-1 keepdims axes contribute a single index and never reorder
/// the sequence).
#[allow(clippy::too_many_arguments)]
fn emit_tensor_reduce_pinned(
    emitter: &mut MlirEmitter,
    dst: ValueId,
    src: ValueId,
    src_shape: &[ShapeDim],
    dims: &[usize],
    axes_norm: &[usize],
    out_shape: &[ShapeDim],
    dtype: &DType,
    kind: ReduceKind,
) {
    let dtype_str = dtype_to_mlir(dtype);
    let src_ty = tensor_type(src_shape, dtype_str);
    let out_ty = tensor_type(out_shape, dtype_str);
    let rank = dims.len();

    // Reduced axes (ascending, deduped) and the kept axes (ascending).
    let mut reduced: Vec<usize> = axes_norm.to_vec();
    reduced.sort_unstable();
    reduced.dedup();
    let keep: Vec<usize> = (0..rank).filter(|i| !reduced.contains(i)).collect();

    let keep_sizes: Vec<usize> = keep.iter().map(|&a| dims[a]).collect();
    let reduced_sizes: Vec<usize> = reduced.iter().map(|&a| dims[a]).collect();
    let reduce_count: usize = reduced_sizes.iter().product::<usize>().max(1);
    let out_elems: usize = keep_sizes.iter().product::<usize>().max(1);

    // Mean divisor literal (float, e.g. "6.0").
    let count_literal = format!("{:.1}", reduce_count as f64);

    let mut elements: Vec<String> = Vec::with_capacity(out_elems);
    let mut out_coord = vec![0usize; keep.len()];
    for _ in 0..out_elems {
        // The elements of this position, in row-major order of the reduced axes.
        let zero = emitter.tmp();
        emitter.write_fmt(format_args!(
            "    {zero} = arith.constant 0.0 : {dtype_str}\n"
        ));
        let mut red_coord = vec![0usize; reduced.len()];
        let mut acc = sum_in_order(zero, reduce_count, |left, term| {
            let right = match term {
                Term::Sum(sum) => sum,
                Term::Element(_) => {
                    let mut full = vec![0usize; rank];
                    let kept = keep.iter().zip(&out_coord);
                    for (&ax, &at) in kept.chain(reduced.iter().zip(&red_coord)) {
                        full[ax] = at;
                    }
                    increment_odometer(&mut red_coord, &reduced_sizes);
                    let ext = emitter.tmp();
                    // `{full:?}` is the index list: `[0, 1]`.
                    emitter.write_fmt(format_args!(
                        "    {ext} = tensor.extract %{}{full:?} : {src_ty}\n",
                        src.0
                    ));
                    ext
                }
            };
            let next = emitter.tmp();
            emitter.write_fmt(format_args!(
                "    {next} = arith.addf {left}, {right} : {dtype_str}\n"
            ));
            next
        });
        if matches!(kind, ReduceKind::Mean) {
            let divisor = emitter.tmp();
            emitter.write_fmt(format_args!(
                "    {} = arith.constant {} : {}\n",
                divisor, count_literal, dtype_str
            ));
            let div = emitter.tmp();
            emitter.write_fmt(format_args!(
                "    {} = arith.divf {}, {} : {}\n",
                div, acc, divisor, dtype_str
            ));
            acc = div;
        }
        elements.push(acc);
        increment_odometer(&mut out_coord, &keep_sizes);
    }

    emitter.write_fmt(format_args!(
        "    %{} = tensor.from_elements {} : {}\n",
        dst.0,
        elements.join(", "),
        out_ty
    ));
    emitter.record_tensor(dst, dtype.clone(), out_shape.to_vec());
}

/// Row-major odometer: increment the last coordinate fastest, carrying up.
/// Wraps to all-zero after the final position (callers only iterate the exact
/// element count, so the wrap is never observed).
fn increment_odometer(coord: &mut [usize], sizes: &[usize]) {
    for i in (0..coord.len()).rev() {
        coord[i] += 1;
        if coord[i] < sizes[i] {
            return;
        }
        coord[i] = 0;
    }
}

/// Tree-shaped `tensor.reduce` lowering — the associative-integer /
/// approximate-float fallback. Kept for integer dtypes (bit-identical by
/// associativity) and for dynamic / over-cap float reductions (approximate
/// surface, NOT claimed strict). See `emit_tensor_reduce`.
#[allow(clippy::too_many_arguments)]
fn emit_tensor_reduce_treeshaped(
    emitter: &mut MlirEmitter,
    dst: ValueId,
    src: ValueId,
    src_shape: &[ShapeDim],
    axes_norm: &[usize],
    out_shape: &[ShapeDim],
    dtype: &DType,
    kind: ReduceKind,
) {
    let dtype = dtype.clone();
    let dtype_str = dtype_to_mlir(&dtype);
    let src_ty = tensor_type(src_shape, dtype_str);
    let out_ty = tensor_type(out_shape, dtype_str);
    let dims_attr = format_dimensions(axes_norm);
    let zero = match dtype {
        DType::F32 | DType::F16 | DType::BF16 => "0.0".to_string(),
        _ => "0".to_string(),
    };
    let add_op = match dtype {
        DType::F32 | DType::F16 | DType::BF16 => "arith.addf",
        _ => "arith.addi",
    };
    let init_name = emitter.tmp();
    emitter.write_fmt(format_args!(
        "    {} = arith.constant {} : {}\n",
        init_name, zero, dtype_str
    ));

    let reduce_result_name = if matches!(kind, ReduceKind::Mean) {
        emitter.tmp()
    } else {
        format!("%{}", dst.0)
    };

    emitter.write_fmt(format_args!(
        "    {} = tensor.reduce %{} init {} {{\n",
        reduce_result_name, src.0, init_name
    ));
    emitter.write_fmt(format_args!(
        "      ^bb0(%elem: {0}, %acc: {0}):\n",
        dtype_str
    ));
    let sum_name = emitter.tmp();
    emitter.write_fmt(format_args!(
        "        {} = {} %acc, %elem : {}\n",
        sum_name, add_op, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "        tensor.yield {} : {}\n",
        sum_name, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "    }} {{dimensions = [{dims_attr}]}} : {src_ty} -> {out_ty}\n",
        dims_attr = dims_attr,
        src_ty = src_ty,
        out_ty = out_ty
    ));

    match kind {
        ReduceKind::Sum => {
            emitter.record_tensor(dst, dtype, out_shape.to_vec());
        }
        ReduceKind::Mean => {
            let count = element_count(src_shape, axes_norm).max(1);
            let count_literal = match dtype {
                DType::F32 | DType::F16 | DType::BF16 => format!("{:.1}", count as f64),
                _ => count.to_string(),
            };
            let extract = emitter.tmp();
            let indices: Vec<String> = out_shape.iter().map(|_| "0".to_string()).collect();
            emitter.write_fmt(format_args!(
                "    {extract} = tensor.extract {result}[{indices}] : {out_ty}\n",
                extract = extract,
                result = reduce_result_name,
                indices = indices.join(", "),
                out_ty = out_ty
            ));

            let divisor = emitter.tmp();
            emitter.write_fmt(format_args!(
                "    {divisor} = arith.constant {count_literal} : {dtype}\n",
                divisor = divisor,
                count_literal = count_literal,
                dtype = dtype_str
            ));
            let div_op = match dtype {
                DType::F32 | DType::F16 | DType::BF16 => "arith.divf",
                _ => "arith.divsi",
            };
            let div_name = emitter.tmp();
            emitter.write_fmt(format_args!(
                "    {div_name} = {div_op} {extract}, {divisor} : {dtype}\n",
                div_name = div_name,
                div_op = div_op,
                extract = extract,
                divisor = divisor,
                dtype = dtype_str
            ));
            emitter.write_fmt(format_args!(
                "    %{} = tensor.from_elements {div_name} : {}\n",
                dst.0,
                out_ty,
                div_name = div_name
            ));
            emitter.record_tensor(dst, dtype, out_shape.to_vec());
        }
    }
}

fn emit_tensor_reshape(
    emitter: &mut MlirEmitter,
    dst: ValueId,
    src: ValueId,
    new_shape: &[ShapeDim],
) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let dtype_str = dtype_to_mlir(&src_info.dtype);
    let src_ty = tensor_type(&src_info.shape, dtype_str);
    let dst_ty = tensor_type(new_shape, dtype_str);
    emitter.write_fmt(format_args!(
        "    %{} = tensor.reshape %{} : {} -> {}\n",
        dst.0, src.0, src_ty, dst_ty
    ));
    emitter.record_tensor(dst, src_info.dtype, new_shape.to_vec());
}

fn emit_expand_dims(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId, axis: i64) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let mut shape = src_info.shape.clone();
    let axis_norm = axis.clamp(0, shape.len() as i64) as usize;
    shape.insert(axis_norm, ShapeDim::Known(1));
    emit_tensor_reshape(emitter, dst, src, &shape);
}

fn emit_squeeze(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId, axes: &[i64]) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let norm_axes = normalize_axes(axes, src_info.shape.len());
    let mut shape = Vec::new();
    for (i, dim) in src_info.shape.iter().enumerate() {
        if norm_axes.contains(&i) {
            continue;
        }
        shape.push(dim.clone());
    }
    emit_tensor_reshape(emitter, dst, src, &shape);
}

fn emit_transpose(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId, perm: &[i64]) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let rank = src_info.shape.len();
    let perm_norm = if perm.is_empty() {
        (0..rank).rev().collect::<Vec<_>>()
    } else {
        normalize_axes(perm, rank)
    };
    let dtype_str = dtype_to_mlir(&src_info.dtype);
    let src_ty = tensor_type(&src_info.shape, dtype_str);
    let mut dst_shape = vec![ShapeDim::Known(1); rank];
    for (i, &axis) in perm_norm.iter().enumerate() {
        if let Some(dim) = src_info.shape.get(axis) {
            dst_shape[i] = dim.clone();
        }
    }
    let dst_ty = tensor_type(&dst_shape, dtype_str);
    let perm_str = perm_norm
        .iter()
        .map(|p| p.to_string())
        .collect::<Vec<_>>()
        .join(", ");
    emitter.write_fmt(format_args!(
        "    %{} = linalg.transpose %{} [ {} ] : {} -> {}\n",
        dst.0, src.0, perm_str, src_ty, dst_ty
    ));
    emitter.record_tensor(dst, src_info.dtype, dst_shape);
}

fn emit_dot(emitter: &mut MlirEmitter, dst: ValueId, a: ValueId, b: ValueId) {
    let dtype = emitter
        .tensor_info(&a)
        .map(|info| info.dtype.clone())
        .or_else(|| emitter.tensor_info(&b).map(|info| info.dtype.clone()))
        .unwrap_or(DType::F32);
    let dtype_str = dtype_to_mlir(&dtype);
    let vec_ty = format!("tensor<?x{}>", dtype_str);
    let out_ty = tensor_type(&[], dtype_str);
    emitter.write_fmt(format_args!(
        "    %{} = linalg.dot ins(%{} : {vec_ty}, %{} : {vec_ty}) -> {out_ty}\n",
        dst.0,
        a.0,
        b.0,
        vec_ty = vec_ty,
        out_ty = out_ty
    ));
    emitter.record_tensor(dst, dtype, vec![]);
}

fn emit_matmul(emitter: &mut MlirEmitter, dst: ValueId, a: ValueId, b: ValueId) {
    let a_info = emitter
        .tensor_info(&a)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let b_info = emitter
        .tensor_info(&b)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: a_info.dtype.clone(),
            shape: vec![],
        });
    let dtype = a_info.dtype.clone();
    let dtype_str = dtype_to_mlir(&dtype);
    let a_ty = if a_info.shape.is_empty() {
        format!("tensor<?x{}>", dtype_str)
    } else {
        tensor_type(&a_info.shape, dtype_str)
    };
    let b_ty = if b_info.shape.is_empty() {
        format!("tensor<?x{}>", dtype_str)
    } else {
        tensor_type(&b_info.shape, dtype_str)
    };
    let mut out_shape = Vec::new();
    if a_info.shape.len() >= 2 && b_info.shape.len() >= 2 {
        for dim in &a_info.shape[..a_info.shape.len() - 1] {
            out_shape.push(dim.clone());
        }
        out_shape.push(b_info.shape.last().cloned().unwrap_or(ShapeDim::Known(1)));
    }
    let out_ty = if out_shape.is_empty() {
        format!("tensor<?x{}>", dtype_str)
    } else {
        tensor_type(&out_shape, dtype_str)
    };
    emitter.write_fmt(format_args!(
        "    %{} = linalg.matmul ins(%{} : {}, %{} : {}) -> {}\n",
        dst.0, a.0, a_ty, b.0, b_ty, out_ty
    ));
    emitter.record_tensor(dst, dtype, out_shape);
}

fn emit_index(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId, indices: &[IndexSpec]) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let dtype_str = dtype_to_mlir(&src_info.dtype);
    let src_ty = tensor_type(&src_info.shape, dtype_str);
    let ordered: Vec<String> = if src_info.shape.is_empty() {
        Vec::new()
    } else {
        let mut coords = vec!["0".to_string(); src_info.shape.len()];
        for spec in indices {
            let axis = spec.axis.clamp(0, src_info.shape.len() as i64 - 1) as usize;
            coords[axis] = spec.index.to_string();
        }
        coords
    };
    let indices_str = ordered.join(", ");
    emitter.write_fmt(format_args!(
        "    %{} = tensor.extract %{}[{}] : {}\n",
        dst.0, src.0, indices_str, src_ty
    ));
    emitter.record_tensor(dst, src_info.dtype, vec![]);
}

fn emit_slice(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId, dims: &[SliceSpec]) {
    let src_info = emitter
        .tensor_info(&src)
        .cloned()
        .unwrap_or_else(|| TensorInfo {
            dtype: DType::F32,
            shape: vec![],
        });
    let dtype_str = dtype_to_mlir(&src_info.dtype);
    let src_ty = tensor_type(&src_info.shape, dtype_str);
    let rank = src_info.shape.len();
    let name = emitter.tmp();
    let mut offsets = vec!["0".to_string(); rank];
    let mut strides = vec!["1".to_string(); rank];
    let mut dst_shape = src_info.shape.clone();
    let mut sizes = mlir_dynamic::sizes(&mut emitter.out, &name, &src_info.shape, |axis| {
        SizeOf(src, &src_ty, axis)
    });
    for spec in dims.iter().filter(|_| rank > 0) {
        let axis = spec.axis.clamp(0, rank as i64 - 1) as usize;
        let (start, stride) = (spec.start.max(0), spec.stride.max(1));
        offsets[axis] = start.to_string();
        strides[axis] = stride.to_string();
        let end = match (spec.end, &src_info.shape[axis]) {
            (Some(end), _) => Some(end),
            (None, ShapeDim::Known(n)) => Some(*n as i64),
            (None, ShapeDim::Sym(_)) => None,
        };
        if let Some(end) = end {
            let len = (end.max(start) - start) as usize;
            let len = len.div_ceil(stride as usize);
            dst_shape[axis] = ShapeDim::Known(len);
            sizes[axis] = len.to_string();
        } else if start > 0 || stride > 1 {
            let (whole, size) = (sizes[axis].clone(), format!("{name}_s{axis}"));
            emitter.write_fmt(format_args!(
                "    {size} = affine.apply affine_map<(d0) -> ((d0 - {start}) ceildiv {stride})>({whole})\n"
            ));
            sizes[axis] = size;
        }
    }
    let dst_ty = tensor_type(&dst_shape, dtype_str);
    emitter.write_fmt(format_args!(
        "    %{} = tensor.extract_slice %{}[{}] [{}] [{}] : {} to {}\n",
        dst.0,
        src.0,
        offsets.join(", "),
        sizes.join(", "),
        strides.join(", "),
        src_ty,
        dst_ty
    ));
    emitter.record_tensor(dst, src_info.dtype, dst_shape);
}

/// `dst[.., i, ..] = src[.., indices[i], ..]` on `axis`, one slice for each index.
fn emit_gather(emitter: &mut MlirEmitter, dst: ValueId, src: ValueId, indices: ValueId, axis: i64) {
    let missing = |dtype| TensorInfo {
        dtype,
        shape: vec![],
    };
    let src_info = emitter.tensor_info(&src).cloned();
    let src_info = src_info.unwrap_or_else(|| missing(DType::F32));
    let idx_info = emitter.tensor_info(&indices).cloned();
    let idx_info = idx_info.unwrap_or_else(|| missing(DType::I32));
    let (dtype_str, idx_str) = (
        dtype_to_mlir(&src_info.dtype),
        dtype_to_mlir(&idx_info.dtype),
    );
    let src_ty = tensor_type(&src_info.shape, dtype_str);
    let idx_ty = tensor_type(&idx_info.shape, idx_str);
    let rank = src_info.shape.len();
    let axis = axis.clamp(0, (rank as i64 - 1).max(0)) as usize;
    let count = idx_info.shape.first().cloned();
    let count = count.unwrap_or(ShapeDim::Known(0));
    let with_axis = |dim: &ShapeDim| {
        let mut shape = src_info.shape.clone();
        if let Some(slot) = shape.get_mut(axis) {
            *slot = dim.clone();
        }
        shape
    };
    let (row_shape, result_shape) = (with_axis(&ShapeDim::Known(1)), with_axis(&count));
    let row_ty = tensor_type(&row_shape, dtype_str);
    let result_ty = tensor_type(&result_shape, dtype_str);
    let source = |dim: usize| match dim == axis {
        true => SizeOf(indices, &idx_ty, 0),
        false => SizeOf(src, &src_ty, dim),
    };
    let t = emitter.tmp();
    let out = &mut emitter.out;
    mlir_dynamic::empty(out, &t, &result_shape, &result_ty, source);
    match &count {
        ShapeDim::Known(n) => writeln!(out, "    {t}_n = arith.constant {n} : index").unwrap(),
        ShapeDim::Sym(_) => mlir_dynamic::dim(out, &format!("{t}_n"), &source(axis)),
    }
    let row = mlir_dynamic::sizes(out, &format!("{t}_row"), &row_shape, source).join(", ");
    let at = |index: &str| {
        let mut offsets = vec!["0"; rank];
        if let Some(slot) = offsets.get_mut(axis) {
            *slot = index;
        }
        offsets.join(", ")
    };
    let ones = vec!["1"; rank].join(", ");
    let (from, to) = (at(&format!("{t}_k")), at("%i0"));
    let dst = dst.0;
    let (src_id, idx_id) = (src.0, indices.0);
    emitter.write_fmt(format_args!(
        "    {t}_0 = arith.constant 0 : index\n    {t}_1 = arith.constant 1 : index\n    \
         %{dst} = scf.for %i0 = {t}_0 to {t}_n step {t}_1 iter_args(%acc = {t}) -> ({result_ty}) {{\n      \
         {t}_i = tensor.extract %{idx_id}[%i0] : {idx_ty}\n      \
         {t}_k = arith.index_cast {t}_i : {idx_str} to index\n      \
         {t}_r = tensor.extract_slice %{src_id}[{from}] [{row}] [{ones}] : {src_ty} to {row_ty}\n      \
         {t}_u = tensor.insert_slice {t}_r into %acc[{to}] [{row}] [{ones}] : {row_ty} into {result_ty}\n      \
         scf.yield {t}_u : {result_ty}\n    }}\n"
    ));
    emitter.record_tensor(ValueId(dst), src_info.dtype, result_shape);
}

fn dtype_to_mlir(dtype: &DType) -> &str {
    match dtype {
        DType::I32 => "i32",
        // RFC 0012 Phase A — new dtypes. Q16 stores as i32 (same backing
        // representation; the dtype tag is compile-time-only per §3.4).
        // I64 and F64 lower to their MLIR counterparts.
        DType::Q16 => "i32",
        DType::I64 => "i64",
        DType::F64 => "f64",
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
    }
}

fn tensor_type(shape: &[ShapeDim], dtype: &str) -> String {
    if shape.is_empty() {
        return format!("tensor<{}>", dtype);
    }

    let dims = shape
        .iter()
        .map(|d| match d {
            ShapeDim::Known(n) => n.to_string(),
            ShapeDim::Sym(_) => "?".to_string(), // dynamic dim is `?` in the ranked tensor grammar
        })
        .collect::<Vec<_>>()
        .join("x");

    format!("tensor<{}x{}>", dims, dtype)
}

fn format_fill(fill: Option<f64>, dtype: &DType) -> String {
    match (fill, dtype) {
        // Spec 3.3: i32 `Q(x)`; out of range prints the refusal name (mlir-opt rejects it).
        (Some(value), DType::Q16) => crate::opt::fold::q16_const(value)
            .map_or("Q16ConstantOutOfRange".to_string(), |q| q.to_string()),
        (Some(value), DType::F64 | DType::F32 | DType::F16 | DType::BF16) => {
            if value.fract() == 0.0 {
                format!("{:.1}", value)
            } else {
                value.to_string()
            }
        }
        (Some(value), _) if value.fract() == 0.0 => (value as i64).to_string(),
        (Some(value), _) => value.to_string(),
        (None, DType::F64 | DType::F32 | DType::F16 | DType::BF16) => "0.0".to_string(),
        (None, _) => "0".to_string(),
    }
}

fn normalize_axes(axes: &[i64], rank: usize) -> Vec<usize> {
    axes.iter()
        .map(|axis| {
            let mut idx = *axis;
            if idx < 0 {
                idx += rank as i64;
            }
            idx.clamp(0, rank.saturating_sub(1) as i64) as usize
        })
        .collect()
}

fn reduce_shape(shape: &[ShapeDim], axes: &[usize], keepdims: bool) -> Vec<ShapeDim> {
    if keepdims {
        let mut out = shape.to_vec();
        for &axis in axes {
            if axis < out.len() {
                out[axis] = ShapeDim::Known(1);
            }
        }
        return out;
    }

    shape
        .iter()
        .enumerate()
        .filter_map(|(i, dim)| {
            if axes.contains(&i) {
                None
            } else {
                Some(dim.clone())
            }
        })
        .collect()
}

fn format_dimensions(axes: &[usize]) -> String {
    axes.iter()
        .map(|axis| axis.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

fn element_count(shape: &[ShapeDim], axes: &[usize]) -> usize {
    axes.iter()
        .map(|&axis| match shape.get(axis) {
            Some(ShapeDim::Known(n)) => *n,
            _ => 1,
        })
        .product()
}

/// Emit MLIR for Conv2dGradInput (backward pass w.r.t. input).
///
/// Emits a stub that allocates a zero-filled output tensor of the correct shape.
/// Full computation is deferred to runtime or a specialized backend lowering pass.
#[allow(clippy::too_many_arguments)]
fn emit_conv2d_grad_input(
    emitter: &mut MlirEmitter,
    dst: ValueId,
    dy: ValueId,
    filter: ValueId,
    input_shape: [usize; 4],
    stride_h: usize,
    stride_w: usize,
    padding: ConvPadding,
) {
    let [n, h, w, c] = input_shape;
    let dtype_str = "f32";
    let out_ty = format!("tensor<{}x{}x{}x{}x{}>", n, h, w, c, dtype_str);

    // Allocate output tensor initialized to zero
    let empty_name = emitter.tmp();
    let zero_name = emitter.tmp();
    emitter.write_fmt(format_args!(
        "    {} = tensor.empty() : {}\n",
        empty_name, out_ty
    ));
    emitter.write_fmt(format_args!(
        "    {} = arith.constant 0.0 : {}\n",
        zero_name, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "    %{} = linalg.fill ins({} : {}) outs({} : {}) -> {}\n",
        dst.0, zero_name, dtype_str, empty_name, out_ty, out_ty
    ));

    // Record padding and stride info as comments for debugging
    let padding_str = match padding {
        ConvPadding::Valid => "valid",
        ConvPadding::Same => "same",
    };
    emitter.write_fmt(format_args!(
        "    // conv2d_grad_input: dy=%{}, filter=%{}, strides=({},{}), padding={}\n",
        dy.0, filter.0, stride_h, stride_w, padding_str
    ));
    emitter.write_line("    // Full computation deferred to runtime or specialized lowering");

    emitter.record_tensor(
        dst,
        DType::F32,
        input_shape.iter().map(|d| ShapeDim::Known(*d)).collect(),
    );
}

/// Emit MLIR for Conv2dGradFilter (backward pass w.r.t. filter).
///
/// Emits a stub that allocates a zero-filled output tensor of the correct shape.
/// Full computation is deferred to runtime or a specialized backend lowering pass.
#[allow(clippy::too_many_arguments)]
fn emit_conv2d_grad_filter(
    emitter: &mut MlirEmitter,
    dst: ValueId,
    input: ValueId,
    dy: ValueId,
    filter_shape: [usize; 4],
    stride_h: usize,
    stride_w: usize,
    padding: ConvPadding,
) {
    let [kh, kw, c, o] = filter_shape;
    let dtype_str = "f32";
    let out_ty = format!("tensor<{}x{}x{}x{}x{}>", kh, kw, c, o, dtype_str);

    // Allocate output tensor initialized to zero
    let empty_name = emitter.tmp();
    let zero_name = emitter.tmp();
    emitter.write_fmt(format_args!(
        "    {} = tensor.empty() : {}\n",
        empty_name, out_ty
    ));
    emitter.write_fmt(format_args!(
        "    {} = arith.constant 0.0 : {}\n",
        zero_name, dtype_str
    ));
    emitter.write_fmt(format_args!(
        "    %{} = linalg.fill ins({} : {}) outs({} : {}) -> {}\n",
        dst.0, zero_name, dtype_str, empty_name, out_ty, out_ty
    ));

    // Record padding and stride info as comments for debugging
    let padding_str = match padding {
        ConvPadding::Valid => "valid",
        ConvPadding::Same => "same",
    };
    emitter.write_fmt(format_args!(
        "    // conv2d_grad_filter: input=%{}, dy=%{}, strides=({},{}), padding={}\n",
        input.0, dy.0, stride_h, stride_w, padding_str
    ));
    emitter.write_line("    // Full computation deferred to runtime or specialized lowering");

    emitter.record_tensor(
        dst,
        DType::F32,
        filter_shape.iter().map(|d| ShapeDim::Known(*d)).collect(),
    );
}
