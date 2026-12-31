// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Lowering entry wrapper (keeps the lowerer under its size ceiling). It owns the `std.posix`
//! link-name step: that module's `close`, `open`, ... are emitted as `mind_posix_*`, so a
//! program that declares the C name in an `extern "C"` block still links to libc.

#[cfg(feature = "cross-module-imports")]
use super::canonical_producers;
use super::{HashMap, IRModule, Instr, LoweringContext, ScopeMap, ValueId, ast};
use crate::eval::materialization::ConstRefusal;
#[cfg(feature = "std-surface")]
use crate::ir::byte_index::ByteIndexRows;
use crate::opt::fold;
use crate::types::{DType, ShapeDim};

/// Lower one whole module; every module lowering enters here. The file scope is installed
/// before `visible_fns` runs, so `std.posix` admission matches type-checking.
pub(super) fn lower_module(module: &ast::Module, context: &mut LoweringContext) -> IRModule {
    let read = crate::type_checker::local_qualifier::unfold(module);
    let module = read.as_ref().unwrap_or(module);
    #[cfg(feature = "cross-module-imports")]
    let _file_scope = crate::type_checker::cross_module_types::seen::file_scope(module);
    let _link_names = crate::project::link_names::FileScope::install(module);
    #[cfg_attr(not(feature = "std-surface"), allow(unused_mut))]
    let mut ir = super::lower_to_ir_inner(module, context);
    // Asked here, where each declaration has the name that the list writes: a pass can change it.
    #[cfg(feature = "ffi-c-user")]
    super::callable_exports::retain_c_abi_exports(&module.items, &mut ir);
    #[cfg(feature = "cross-module-imports")]
    super::imported_instances::declare(&mut ir);
    #[cfg(feature = "std-surface")]
    {
        ir.add_byte_index("", std::mem::take(&mut context.byte_index));
        crate::opt::hidden_names::publish(&mut ir);
    }
    ir
}

/// Refuse the module for `operation` at `span`: the caller discards the empty IR.
pub(super) fn refuse(
    context: &mut LoweringContext,
    operation: &'static str,
    span: ast::Span,
) -> IRModule {
    use crate::eval::materialization::MaterializationRefusal as M;
    let (start, end) = (span.start(), span.end());
    #[cfg(feature = "std-surface")]
    if operation == super::super::int_types::float_payload::WHAT {
        context
            .refusal
            .get_or_insert(M::FloatBesidePayload { start, end });
        return IRModule::new();
    }
    context
        .refusal
        .get_or_insert(M::UnsupportedLoweringOperation {
            operation,
            start,
            end,
        });
    IRModule::new()
}

#[cfg(feature = "std-surface")]
pub(super) const ARRAY_STORE: &str = "store in a fixed array inside a loop, a branch, a region or \
                                      an expression (move it out, into a new array that a loop fills \
                                      from the elements of the old one)";

/// `base` with `value` at `index`, a new array. Each store in a fixed array that a statement
/// carries on goes through here, so one from inside a region to an array outside it is refused,
/// whatever its value and its index hold.
#[cfg(feature = "std-surface")]
pub(super) fn array_store(
    ir: &mut IRModule,
    context: &mut LoweringContext,
    store: &ast::Node,
    [base, index, value]: [ValueId; 3],
) -> ValueId {
    if context.region_stores.contains(&store.span()) {
        refuse(context, ARRAY_STORE, store.span());
    }
    let dst = ir.fresh();
    ir.instrs.push(Instr::ArrayStore {
        dst,
        base,
        index,
        value,
    });
    dst
}

impl IRModule {
    /// Push a function definition, renaming a `std.posix` function to its link name.
    pub(super) fn push_fn_def(&mut self, def: Instr) {
        #[cfg(feature = "cross-module-imports")]
        let def = {
            let mut def = def;
            if let Instr::FnDef { name, .. } = &mut def {
                let symbol = posix::link_name(name);
                posix::alias_signature(self, name, &symbol);
                *name = symbol;
            }
            def
        };
        self.instrs.push(def);
    }

    /// Give the function that was pushed last its `bytes[N]` accesses, and `rows`
    /// back to the scope around it.
    #[cfg(feature = "std-surface")]
    pub(super) fn take_byte_index(&mut self, rows: &mut ByteIndexRows, outer: ByteIndexRows) {
        let own = std::mem::replace(rows, outer);
        if let Some(Instr::FnDef { name, .. }) = self.instrs.last() {
            let name = name.clone();
            self.add_byte_index(&name, own);
        }
    }

    #[cfg(feature = "std-surface")]
    fn add_byte_index(&mut self, symbol: &str, rows: ByteIndexRows) {
        if !rows.is_empty() {
            self.byte_index.insert(symbol.to_string(), rows);
        }
    }
}

/// The callee symbol of a call: the generic instance name when the call
/// matches the bounded mono slice, else the callee, then its `std.posix`
/// link name when it resolves there.
pub(super) fn call_name(
    ir: &mut IRModule,
    callee: &str,
    args: &[ast::Node],
    span: ast::Span,
) -> String {
    #[cfg(feature = "cross-module-imports")]
    let instance = super::imported_instances::call(callee, args, span);
    #[cfg(not(feature = "cross-module-imports"))]
    let instance = super::try_register_mono_instance(callee, args);
    let name = instance.unwrap_or_else(|| callee.to_string());
    #[cfg(feature = "cross-module-imports")]
    let name = posix::call_symbol(ir, name, callee, span);
    #[cfg(not(feature = "cross-module-imports"))]
    let _ = ir;
    crate::project::link_names::call(name, callee, span)
}

#[cfg(feature = "cross-module-imports")]
mod posix {
    use super::IRModule;
    use crate::{eval::callees::signature_in, project::active_module_table as table};

    pub(super) fn link_name(name: &str) -> String {
        table::link_name(
            crate::qualified_enums::current_module_path().as_deref(),
            name,
        )
    }

    /// The renamed symbol inherits the source name's signature, if any.
    pub(super) fn alias_signature(ir: &mut IRModule, name: &str, symbol: &str) {
        if symbol != name && signature_in(ir, symbol).is_none() {
            if let Some(signature) = signature_in(ir, name) {
                ir.fn_signatures.insert(symbol.to_string(), signature);
            }
        }
    }

    /// A call qualified with a `std.posix` path (`posix.close(fd)`) always
    /// links to the module, even when a local extern has the bare name; a
    /// bare call does when it resolves to `std.posix`.
    pub(super) fn call_symbol(
        ir: &mut IRModule,
        name: String,
        callee: &str,
        span: crate::ast::Span,
    ) -> String {
        if !table::is_qualified_posix_call(span) {
            let symbol = link_name(&name);
            alias_signature(ir, &name, &symbol);
            return symbol;
        }
        let symbol = format!("mind_posix_{name}");
        if let Some(sig) = table::qualified_import_fn(span, callee) {
            ir.fn_signatures
                .insert(symbol.clone(), (sig.param_types, sig.ret_type));
        }
        alias_signature(ir, &name, &symbol);
        symbol
    }
}

#[inline]
pub(super) fn lower_expr(
    node: &ast::Node,
    ir: &mut IRModule,
    env: &ScopeMap<ValueId>,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<crate::ast::Span, String>,
    context: &mut LoweringContext,
) -> ValueId {
    let id = super::lower_expr_inner(node, ir, env, struct_env, receiver_types, context);
    #[cfg(feature = "cross-module-imports")]
    if context.canonical_active() && !context.canonical_failed() {
        canonical_producers::record_checked_expr(node, id, context);
    }
    id
}

#[inline]
pub(super) fn validated_value(
    _context: &mut LoweringContext,
    _source: &ast::Node,
    value: ValueId,
) -> ValueId {
    #[cfg(feature = "cross-module-imports")]
    _context.canonical_validate_return(_source.span(), value);
    value
}

#[inline]
pub(super) fn ret(
    context: &mut LoweringContext,
    source: Option<&ast::Node>,
    value: Option<ValueId>,
) -> Option<ValueId> {
    if let (Some(source), Some(value)) = (source, value) {
        Some(validated_value(context, source, value))
    } else {
        value
    }
}

/// Stop lowering at `at` with a named constant refusal (the historical paths
/// stored 0 or a saturated value for it, a silent wrong value).
pub(super) fn refuse_const(
    cx: &mut LoweringContext,
    kind: ConstRefusal,
    op: &'static str,
    at: &ast::Node,
) {
    let span = at.span();
    cx.refusal
        .get_or_insert(kind.at(op, span.start(), span.end()));
}

/// The dense bits of a literal's elements (`fold::dense_elem_bits`), or `None`
/// after a named refusal at `at`.
pub(super) fn dense_bits<'a>(
    elements: impl IntoIterator<Item = &'a ast::Node>,
    dtype: &DType,
    op: &'static str,
    at: &ast::Node,
    cx: &mut LoweringContext,
) -> Option<Vec<u64>> {
    let bits = elements
        .into_iter()
        .map(|e| fold::dense_elem_bits(e, dtype));
    bits.collect::<Result<Vec<u64>, _>>()
        .map_err(|e| refuse_const(cx, e.into(), op, at))
        .ok()
}

/// The shape of a nested array literal and its leaves in row-major order.
#[derive(Default)]
struct Nest<'a> {
    dims: Vec<usize>,
    leaf_depth: Option<usize>,
    leaves: Vec<&'a ast::Node>,
}

impl<'a> Nest<'a> {
    /// False when the nest is ragged: siblings of unequal length, or a leaf and a
    /// list at one level, or leaves at two depths.
    fn walk(&mut self, elems: &'a [ast::Node], depth: usize) -> bool {
        if depth == self.dims.len() {
            self.dims.push(elems.len());
        }
        if self.dims[depth] != elems.len() {
            return false;
        }
        for e in elems {
            if let ast::Node::ArrayLit { elements, .. } = e {
                if !self.walk(elements, depth + 1) {
                    return false;
                }
            } else {
                if *self.leaf_depth.get_or_insert(depth + 1) != depth + 1 {
                    return false;
                }
                self.leaves.push(e);
            }
        }
        true
    }
}

/// A dense tensor literal `[e0, ..]` or a nested `[[..], ..]` of constants,
/// flattened row-major into one `ConstDenseTensor`. `Some` when this handled
/// the literal (built or refused by name); `None` leaves a flat literal whose
/// count is not the shape product, or a symbolic shape, to the type checker.
/// A nest that is ragged or does not have the declared shape is `RaggedNest`; a
/// leaf count that is not the shape product is `DenseLeafCount`.
pub(super) fn dense_literal(
    ir: &mut IRModule,
    elements: &[ast::Node],
    dtype: &DType,
    shape: &[ShapeDim],
    value: &ast::Node,
    cx: &mut LoweringContext,
) -> Option<ValueId> {
    let op = "dense_tensor_literal";
    let known: Option<Vec<usize>> = shape
        .iter()
        .map(|d| match d {
            ShapeDim::Known(n) => Some(*n),
            _ => None,
        })
        .collect();
    let nested = elements
        .iter()
        .any(|e| matches!(e, ast::Node::ArrayLit { .. }));
    let leaves: Vec<&ast::Node> = if nested {
        let known = known?;
        let mut nest = Nest::default();
        let regular =
            nest.walk(elements, 0) && nest.leaf_depth.is_none_or(|d| d == nest.dims.len());
        if !regular {
            refuse_const(cx, ConstRefusal::RaggedNest, op, value);
            return Some(ir.fresh());
        }
        let want = known.iter().try_fold(1usize, |n, k| n.checked_mul(*k));
        if want != Some(nest.leaves.len()) {
            refuse_const(cx, ConstRefusal::DenseLeafCount, op, value);
            return Some(ir.fresh());
        }
        if nest.dims != known {
            refuse_const(cx, ConstRefusal::RaggedNest, op, value);
            return Some(ir.fresh());
        }
        nest.leaves
    } else {
        let expected: usize = known.map_or(0, |k| k.iter().product());
        if expected != elements.len() {
            return None;
        }
        elements.iter().collect()
    };
    if !cx.charge_static_elements(leaves.len(), false) {
        return Some(ir.fresh());
    }
    let Some(data) = dense_bits(leaves, dtype, op, value, cx) else {
        return Some(ir.fresh());
    };
    let dst = ir.fresh();
    let (dtype, shape) = (dtype.clone(), shape.to_vec());
    ir.instrs.push(Instr::ConstDenseTensor {
        dst,
        dtype,
        shape,
        data,
    });
    Some(dst)
}

/// A constant scalar fill of a tensor binding. Q16.16 stores Q(x) in every
/// element as a dense constant (spec 3.3; the scalar `ConstTensor` fill has no
/// Q16.16 form). An integer tensor refuses a fill its element type does not
/// hold exactly. `Some` when this handled the fill (built or refused).
pub(super) fn const_fill(
    ir: &mut IRModule,
    value: &ast::Node,
    dtype: &DType,
    shape: &[ShapeDim],
    cx: &mut LoweringContext,
) -> Option<ValueId> {
    if matches!(value, ast::Node::ArrayLit { .. }) {
        return None;
    }
    let x = fold::const_float(value)?;
    if !matches!(dtype, DType::Q16) {
        // The IR fill is binary64: an integer it rounds (2^53 + 1) is refused, never stored rounded.
        let int_fill = matches!(dtype, DType::I32 | DType::I64);
        let held = !int_fill || fold::const_int(value).is_none_or(fold::f64_holds_int);
        if held && fold::exact_int_fill(x, dtype) {
            return None;
        }
        refuse_const(cx, ConstRefusal::InexactIntegerFill, "integer_fill", value);
        return Some(ir.fresh());
    }
    let Some(q) = fold::q16_const(x) else {
        refuse_const(cx, ConstRefusal::Q16OutOfRange, "q16_fill", value);
        return Some(ir.fresh());
    };
    let known = |n: usize, d: &ShapeDim| match d {
        ShapeDim::Known(k) => n.checked_mul(*k),
        _ => None,
    };
    let Some(n) = shape.iter().try_fold(1usize, known) else {
        refuse_const(
            cx,
            ConstRefusal::Q16Unsupported,
            "q16_fill_symbolic_shape",
            value,
        );
        return Some(ir.fresh());
    };
    if !cx.charge_static_elements(n, false) {
        return Some(ir.fresh());
    }
    let (dst, data) = (ir.fresh(), vec![q as u32 as u64; n]);
    let (dtype, shape) = (DType::Q16, shape.to_vec());
    ir.instrs.push(Instr::ConstDenseTensor {
        dst,
        dtype,
        shape,
        data,
    });
    Some(dst)
}

/// The room for the instructions of a module with `items` items. A short script needs few of
/// them, and a large block has the allocator tidy its lists.
pub(super) fn instruction_room(items: usize) -> usize {
    match items {
        0..=16 => 2 * items + 2,
        _ => items.saturating_mul(8),
    }
}
