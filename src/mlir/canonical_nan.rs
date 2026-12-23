// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Every NaN whose bits a program can see is one NaN: `0x7FF8000000000000` for
//! f64 and `0x7FC00000` for f32. A payload is not kept.
//!
//! IEEE 754 leaves the sign and the payload of a computed NaN open: a processor
//! and a constant folder may choose different ones. [`step`] therefore stands at
//! every [`Place`] that makes float bits or shows them.
//!
//! The step works on the INTEGER bits: `(bits & !sign) > infinity`, then a
//! selection of integers. A selection of floats (`x != x ? nan : x`) is not
//! usable: LLVM may treat all NaNs as equal and then removes it.

use super::{LoweringContext, ValueKind};
use crate::ir::ValueId;

/// The places that make float bits or show them. An emitter names its place, so
/// this list and the emitters cannot part (tests/canonical_nan_places.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// `__mind_f64_to_bits`: enum payloads, float cells of a record, source calls.
    ToBits,
    /// `__mind_bits_to_f64`.
    FromBits,
    /// f32 to f64, f64 to f32, and a cast to the same type.
    Cast,
    /// An argument of an `extern "C"` call.
    ExternArg,
    /// The result of an `extern "C"` call.
    ExternResult,
    /// The result of a function that a host can call: a float, or each element of an array.
    HostResult,
    /// A float edge of a merge column that carries integers.
    MergeColumn,
    /// The store of one float element into an array.
    ArrayStore,
    /// The store of each element of a tensor operation.
    TensorStore,
    /// The final value of a vector kernel, given as f32 bits in an i64.
    KernelResult,
    /// The final store of a vector kernel.
    KernelStore,
}

impl Place {
    /// The place in the names of the registers of its step, so that emitted text shows it.
    fn tag(self) -> &'static str {
        match self {
            Place::ToBits => "tobits",
            Place::FromBits => "frombits",
            Place::Cast => "cast",
            Place::ExternArg => "extarg",
            Place::ExternResult => "extret",
            Place::HostResult => "hostret",
            Place::MergeColumn => "merge",
            Place::ArrayStore => "store",
            Place::TensorStore => "tensor",
            Place::KernelResult => "kernelret",
            Place::KernelStore => "kernelstore",
        }
    }
}

/// A float register type: `f32`, `f64`, or a vector of one of them.
#[derive(Clone, Copy)]
pub(super) struct FloatTy {
    wide: bool,
    lanes: Option<usize>,
}

pub(super) const F32: FloatTy = FloatTy {
    wide: false,
    lanes: None,
};
pub(super) const F64: FloatTy = FloatTy {
    wide: true,
    lanes: None,
};

/// The float type of a scalar MLIR type name; `None` for every other type.
pub(super) fn scalar(ty: &str) -> Option<FloatTy> {
    match ty {
        "f32" => Some(F32),
        "f64" => Some(F64),
        _ => None,
    }
}

impl FloatTy {
    pub(super) fn vector(self, lanes: usize) -> Self {
        FloatTy {
            lanes: Some(lanes),
            ..self
        }
    }

    fn of(self, elem: &str) -> String {
        match self.lanes {
            Some(n) => format!("vector<{n}x{elem}>"),
            None => elem.to_string(),
        }
    }

    fn float(self) -> String {
        self.of(if self.wide { "f64" } else { "f32" })
    }

    pub(super) fn int(self) -> String {
        self.of(if self.wide { "i64" } else { "i32" })
    }

    fn literal(self, value: u64) -> String {
        match self.lanes {
            Some(_) => format!("dense<{value}>"),
            None => value.to_string(),
        }
    }

    /// All bits but the sign, the bits of infinity, the canonical NaN.
    fn constants(self) -> [(&'static str, u64); 3] {
        if self.wide {
            [
                ("m", i64::MAX as u64),
                ("i", 0x7FF0 << 48),
                ("q", 0x7FF8 << 48),
            ]
        } else {
            [
                ("m", i32::MAX as u64),
                ("i", 0x7F80 << 16),
                ("q", 0x7FC0 << 16),
            ]
        }
    }
}

/// THE STEP: `dst` = `bits` with every NaN made canonical. Integers in, integers out.
fn step(out: &mut String, at: Place, bits: &str, ty: FloatTy, dst: &str) {
    let t = format!("{}_{}", at.tag(), dst.trim_start_matches('%'));
    let int = ty.int();
    for (name, value) in ty.constants() {
        let value = ty.literal(value);
        line(
            out,
            &format!("%nan{name}_{t} = arith.constant {value} : {int}"),
        );
    }
    line(
        out,
        &format!("%nana_{t} = arith.andi {bits}, %nanm_{t} : {int}"),
    );
    line(
        out,
        &format!("%nanc_{t} = arith.cmpi ugt, %nana_{t}, %nani_{t} : {int}"),
    );
    let kinds = match ty.lanes {
        Some(_) => format!("{}, {int}", ty.of("i1")),
        None => int,
    };
    line(
        out,
        &format!("{dst} = arith.select %nanc_{t}, %nanq_{t}, {bits} : {kinds}"),
    );
}

pub(super) fn line(out: &mut String, text: &str) {
    out.push_str("    ");
    out.push_str(text);
    out.push('\n');
}

/// `dst` = the canonical integer bits of the float `src`.
pub(super) fn to_bits(out: &mut String, at: Place, src: &str, ty: FloatTy, dst: &str) {
    let raw = format!("%nanb_{}", dst.trim_start_matches('%'));
    line(
        out,
        &format!(
            "{raw} = arith.bitcast {src} : {} to {}",
            ty.float(),
            ty.int()
        ),
    );
    step(out, at, &raw, ty, dst);
}

/// `dst` = the float of the integer `bits`, canonical.
pub(super) fn from_bits(out: &mut String, at: Place, bits: &str, ty: FloatTy, dst: &str) {
    let fixed = format!("%nanf_{}", dst.trim_start_matches('%'));
    step(out, at, bits, ty, &fixed);
    line(
        out,
        &format!(
            "{dst} = arith.bitcast {fixed} : {} to {}",
            ty.int(),
            ty.float()
        ),
    );
}

/// `dst` = the float `src`, canonical.
pub(super) fn float(out: &mut String, at: Place, src: &str, ty: FloatTy, dst: &str) {
    let fixed = format!("%nanf_{}", dst.trim_start_matches('%'));
    to_bits(out, at, src, ty, &fixed);
    line(
        out,
        &format!(
            "{dst} = arith.bitcast {fixed} : {} to {}",
            ty.int(),
            ty.float()
        ),
    );
}

impl LoweringContext {
    /// The one place that decides who needs no step: a constant (written
    /// canonical), a value made from an integer, and a value that took the step.
    /// The set holds only values that THIS block of text made: a nested block
    /// starts with an empty one, because there an id can name a loop variable.
    pub(super) fn is_canonical(&self, id: ValueId) -> bool {
        self.canonical_floats.contains(&id)
    }

    pub(super) fn mark_canonical(&mut self, id: ValueId) {
        self.canonical_floats.insert(id);
    }

    /// The name of float `id` with canonical bits; `name` is used when it needs the step.
    pub(super) fn canonical_float(
        &mut self,
        at: Place,
        id: ValueId,
        ty: FloatTy,
        name: String,
    ) -> String {
        if self.is_canonical(id) {
            return format!("%{}", id.0);
        }
        float(&mut self.body, at, &format!("%{}", id.0), ty, &name);
        name
    }

    /// `linalg.yield` of the element `value`.
    pub(super) fn yield_element(&mut self, value: &str, elem: &str) {
        let mut stored = value.to_string();
        if let Some(ty) = scalar(elem) {
            stored = format!("%nany_{}", value.trim_start_matches('%'));
            float(&mut self.body, Place::TensorStore, value, ty, &stored);
        }
        self.emit_line(&format!("      linalg.yield {stored} : {elem}"));
    }

    /// `__mind_f64_to_bits`.
    pub(super) fn emit_f64_to_bits(&mut self, dst: ValueId, src: ValueId) {
        let (d, s) = (format!("%{}", dst.0), format!("%{}", src.0));
        if self.is_canonical(src) {
            line(
                &mut self.body,
                &format!("{d} = arith.bitcast {s} : f64 to i64"),
            );
        } else {
            to_bits(&mut self.body, Place::ToBits, &s, F64, &d);
        }
        self.values.insert(dst, ValueKind::ScalarI64);
    }

    /// `bits` = the f32 result `float` of a vector kernel, as an i32.
    pub(super) fn emit_kernel_bits(&mut self, float: &str, bits: &str) {
        to_bits(&mut self.body, Place::KernelResult, float, F32, bits);
    }

    /// `__mind_bits_to_f64`; the caller records the kind.
    pub(super) fn emit_bits_to_f64(&mut self, dst: ValueId, bits: ValueId) {
        let (d, b) = (format!("%{}", dst.0), format!("%{}", bits.0));
        from_bits(&mut self.body, Place::FromBits, &b, F64, &d);
        self.mark_canonical(dst);
    }

    /// `as f32` / `as f64` of a scalar of MLIR type `from`; the caller records the kind.
    pub(super) fn emit_conv_float(
        &mut self,
        dst: ValueId,
        src: ValueId,
        (from, to): (&str, &str),
        unsigned: bool,
    ) {
        let (d, s) = (format!("%{}", dst.0), format!("%{}", src.0));
        let ty = if to == "f32" { F32 } else { F64 };
        match (from, to) {
            ("f32", "f64") | ("f64", "f32") => {
                let raw = format!("%nanr_{}", dst.0);
                self.emit_line(&format!("    {raw} = {}", resize(&s, to)));
                float(&mut self.body, Place::Cast, &raw, ty, &d);
            }
            ("f32", _) | ("f64", _) if self.is_canonical(src) => {
                self.emit_line(&format!("    {d} = arith.bitcast {s} : {from} to {to}"));
            }
            ("f32", _) | ("f64", _) => float(&mut self.body, Place::Cast, &s, ty, &d),
            _ => {
                let op = if unsigned { "uitofp" } else { "sitofp" };
                self.emit_line(&format!("    {d} = arith.{op} {s} : {from} to {to}"));
            }
        }
        self.mark_canonical(dst);
    }
}

/// The bare change of width of float `src` to `to`. Its result can be any NaN,
/// so it stays in a register until the next [`Place`].
pub(super) fn resize(src: &str, to: &str) -> String {
    match to {
        "f32" => format!("arith.truncf {src} : f64 to f32"),
        _ => format!("arith.extf {src} : f32 to f64"),
    }
}
