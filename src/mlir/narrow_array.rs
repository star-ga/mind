// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Inside a body a fixed array of integers holds `i64` cells. A `[i32; N]` or
//! `[u32; N]` slot of a signature keeps 4-byte elements, the layout that code
//! outside sees, so the array is converted where it crosses that slot.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use super::{LoweringContext, ValueKind, mlir_type, tensor_type};
use crate::ast::TypeAnn;
use crate::ir::{IRModule, ValueId};
use crate::types::{DType, ShapeDim};

/// Per parameter and for the result of a function: `None` when the slot is not
/// a narrow array, else whether its elements are unsigned.
type Slots = (Vec<Option<bool>>, Option<bool>);

/// The slots of the module, and what the body being lowered gives back.
#[derive(Clone, Default)]
pub(super) struct NarrowArrays {
    slots: Rc<BTreeMap<String, Slots>>,
    /// The function of this body declares a narrow array result.
    narrow_result: bool,
    /// How often this function converted a value for a `return`, for the names of these.
    pub(super) returned: Rc<RefCell<BTreeMap<ValueId, usize>>>,
}

fn unsigned_elements(ty: &TypeAnn) -> Option<bool> {
    let TypeAnn::Array { element, .. } = ty else {
        return None;
    };
    match element.as_ref() {
        TypeAnn::ScalarI32 => Some(false),
        TypeAnn::ScalarU32 => Some(true),
        _ => None,
    }
}

pub(super) fn of_module(module: &IRModule) -> NarrowArrays {
    let slots = module.fn_signatures.iter().map(|(name, (params, ret))| {
        let params = params.iter().map(unsigned_elements).collect();
        let ret = ret.as_ref().and_then(unsigned_elements);
        (name.clone(), (params, ret))
    });
    NarrowArrays {
        slots: Rc::new(slots.collect()),
        narrow_result: false,
        returned: Rc::default(),
    }
}

fn extension(unsigned: bool) -> &'static str {
    if unsigned {
        "arith.extui"
    } else {
        "arith.extsi"
    }
}

impl LoweringContext {
    /// The shape of `v`, when it is a tensor with elements of type `dtype`.
    fn cells(&self, v: ValueId, dtype: DType) -> Option<Vec<ShapeDim>> {
        match self.values.get(&v) {
            Some(ValueKind::Tensor { dtype: d, shape }) if *d == dtype => Some(shape.clone()),
            _ => None,
        }
    }

    /// `%out` = `%input` with each element converted by `op`.
    fn convert_array(
        &mut self,
        out: &str,
        input: &str,
        shape: &[ShapeDim],
        (from, to): (&str, &str),
        op: &str,
    ) {
        let (src, dst) = (tensor_type(shape, from), tensor_type(shape, to));
        self.emit_line(&format!("    %ae{out} = tensor.empty() : {dst}"));
        self.emit_line(&format!(
            "    %{out} = linalg.generic {{indexing_maps = [affine_map<(d0) -> (d0)>, \
             affine_map<(d0) -> (d0)>], iterator_types = [\"parallel\"]}} \
             ins(%{input} : {src}) outs(%ae{out} : {dst}) {{"
        ));
        self.emit_line(&format!("    ^bb0(%ai{out}: {from}, %ao{out}: {to}):"));
        self.emit_line(&format!("      %ac{out} = {op} %ai{out} : {from} to {to}"));
        self.emit_line(&format!("      linalg.yield %ac{out} : {to}"));
        self.emit_line(&format!("    }} -> {dst}"));
    }

    /// Widens each narrow array parameter of `name` at the entry of its body:
    /// the signature gets another name, the parameter id is the widened value.
    pub(super) fn array_params(
        &mut self,
        name: &str,
        params: &[(String, ValueId)],
        signature: &mut [String],
    ) {
        self.narrow_arrays.returned = Rc::default();
        let table = Rc::clone(&self.narrow_arrays.slots);
        let Some((slots, result)) = table.get(name) else {
            return;
        };
        self.narrow_arrays.narrow_result = result.is_some();
        for (((_, id), slot), text) in params.iter().zip(slots).zip(signature) {
            let (Some(unsigned), Some(shape)) = (slot, self.cells(*id, DType::I32)) else {
                continue;
            };
            let n = id.0;
            *text = format!("%ap{n}: {}", tensor_type(&shape, "i32"));
            let (out, input) = (n.to_string(), format!("ap{n}"));
            self.convert_array(&out, &input, &shape, ("i32", "i64"), extension(*unsigned));
            let dtype = DType::I64;
            self.values.insert(*id, ValueKind::Tensor { dtype, shape });
        }
    }

    /// Argument `i` of a call when it cannot go as it is: a `bool` of an entry
    /// that keeps one bit, or `i64` cells into a slot of 4-byte elements.
    pub(super) fn slot_argument(
        &mut self,
        callee: &str,
        dst: ValueId,
        i: usize,
        a: ValueId,
    ) -> Option<String> {
        if let Some(one) = self.bool_argument(callee, dst, i, a) {
            return Some(one);
        }
        let slot = self.narrow_arrays.slots.get(callee);
        slot.and_then(|(params, _)| params.get(i).copied().flatten())?;
        let shape = self.cells(a, DType::I64)?;
        let out = format!("ca{}_{i}", dst.0);
        let input = a.0.to_string();
        self.convert_array(&out, &input, &shape, ("i64", "i32"), "arith.trunci");
        Some(format!("%{out}"))
    }

    /// The name that the `func.call` of `callee` gives its result.
    pub(super) fn call_result_name(&self, callee: &str, dst: ValueId) -> String {
        match self.narrow_arrays.slots.get(callee) {
            Some((_, Some(_))) => format!("ar{}", dst.0),
            _ => dst.0.to_string(),
        }
    }

    /// Widens a narrow array result of `callee` into the value `dst`.
    pub(super) fn widen_result(&mut self, callee: &str, dst: ValueId) {
        let Some((_, Some(unsigned))) = self.narrow_arrays.slots.get(callee) else {
            return;
        };
        let unsigned = *unsigned;
        let Some(shape) = self.cells(dst, DType::I32) else {
            return;
        };
        let (out, input) = (dst.0.to_string(), format!("ar{}", dst.0));
        self.convert_array(&out, &input, &shape, ("i32", "i64"), extension(unsigned));
        let dtype = DType::I64;
        self.values.insert(dst, ValueKind::Tensor { dtype, shape });
    }

    /// The cells of `v`, when this body returns them into a narrow array.
    fn narrowed_result(&self, v: ValueId) -> Option<Vec<ShapeDim>> {
        let narrow = self.narrow_arrays.narrow_result;
        self.cells(v, DType::I64).filter(|_| narrow)
    }

    /// Whether the last `return` of this body converts the tensor `v`.
    pub(super) fn narrows_result(&self, v: ValueId) -> bool {
        self.narrowed_result(v).is_some()
    }

    /// The `return` of the tensor `v` at the declared result type.
    pub(super) fn return_tensor(&mut self, v: ValueId) -> Result<(), super::MlirLowerError> {
        if let Some(shape) = self.narrowed_result(v) {
            let (out, input) = (self.return_name("an", v), v.0.to_string());
            self.convert_array(&out, &input, &shape, ("i64", "i32"), "arith.trunci");
            let ty = tensor_type(&shape, "i32");
            self.emit_line(&format!("    return %{out} : {ty}"));
        } else if let Some(kind) = self.values.get(&v) {
            let ty = mlir_type(kind)?;
            self.emit_line(&format!("    return %{} : {ty}", v.0));
        }
        Ok(())
    }

    /// The text of the last `return`, when the body ends in such a tensor.
    pub(super) fn tail_tensor(&mut self, v: ValueId) -> Result<String, super::MlirLowerError> {
        let start = self.body.len();
        self.return_tensor(v)?;
        Ok(self.body.split_off(start))
    }

    /// The text of `value` as an element of a fixed array of `elem`: a narrow
    /// number or a comparison is widened into an `i64` cell by its sign.
    pub(super) fn array_cell(&mut self, dst: ValueId, value: ValueId, elem: &str) -> String {
        let narrow = if self.i1_values.contains(&value) {
            Some(("arith.extui", "i1"))
        } else {
            match self.values.get(&value) {
                Some(ValueKind::ScalarI32) => Some(("arith.extsi", "i32")),
                Some(ValueKind::ScalarU32) => Some(("arith.extui", "i32")),
                _ => None,
            }
        };
        match narrow {
            Some((op, from)) if elem == "i64" => {
                let name = format!("%sw{}", dst.0);
                self.emit_line(&format!("    {name} = {op} {value} : {from} to i64"));
                name
            }
            _ => value.to_string(),
        }
    }
}
