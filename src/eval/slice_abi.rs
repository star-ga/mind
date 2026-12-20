// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Collection sentinels for the current Option-C array/slice ABI.

use crate::ast::TypeAnn;

/// `array<T>` is the public std.vec heap record. Slice parameters carry that
/// same handle, while distinct sentinels keep borrowed capabilities visible to
/// lowering so a slice cannot inherit ownership operations such as `push`.
pub(crate) const ARRAY_VEC_SENTINEL: &str = "vec";
pub(crate) const SLICE_VEC_SENTINEL: &str = "slice";
pub(crate) const MUT_SLICE_VEC_SENTINEL: &str = "slice_mut";

/// The one authority for the dynamic array type: `array<T>` and `Vec<T>` (one
/// type argument) are two spellings of the same std.vec record. Returns `T`.
/// A bare `Vec` (a std.vec or user struct) is a `Named` type, never this.
pub(crate) fn dyn_array_element(ty: &TypeAnn) -> Option<&TypeAnn> {
    match ty {
        TypeAnn::Generic { name, args } if is_dyn_array_name(name) => {
            (args.len() == 1).then(|| &args[0])
        }
        _ => None,
    }
}

/// The two spellings of the dynamic array type head.
pub(crate) fn is_dyn_array_name(name: &str) -> bool {
    matches!(name, "array" | "Vec")
}

/// [`dyn_array_element`] through a module `type` alias (`type Buf = Vec<u8>`).
pub(crate) fn resolved_dyn_array(ty: &TypeAnn) -> Option<TypeAnn> {
    #[cfg(feature = "std-surface")]
    if let TypeAnn::Named(_) = ty {
        return dyn_array_element(&super::type_aliases::resolve_active(ty)).cloned();
    }
    dyn_array_element(ty).cloned()
}

/// A parameter of a dynamic array type passes the handle; `&` of one is a
/// read-only borrow (the slice sentinel), `&mut` of one may store and push.
pub(crate) fn vec_param_sentinel(ty: &TypeAnn) -> Option<&'static str> {
    match ty {
        _ if resolved_dyn_array(ty).is_some() => Some(ARRAY_VEC_SENTINEL),
        TypeAnn::Ref { mutable, target } if dyn_array_element(target).is_some() => {
            Some(if *mutable {
                ARRAY_VEC_SENTINEL
            } else {
                SLICE_VEC_SENTINEL
            })
        }
        TypeAnn::Slice { mutable: true, .. } => Some(MUT_SLICE_VEC_SENTINEL),
        TypeAnn::Slice { mutable: false, .. } => Some(SLICE_VEC_SENTINEL),
        _ => None,
    }
}

pub(crate) fn is_vec_handle_sentinel(name: &str) -> bool {
    matches!(
        name,
        ARRAY_VEC_SENTINEL | SLICE_VEC_SENTINEL | MUT_SLICE_VEC_SENTINEL
    )
}

pub(crate) fn is_mutable_vec_handle_sentinel(name: &str) -> bool {
    matches!(name, ARRAY_VEC_SENTINEL | MUT_SLICE_VEC_SENTINEL)
}

/// `Vec::new()` / `Vec<T>::new()` (the callee keeps its source spelling): the
/// empty dynamic array `vec_new()`, unless the module declares its own `Vec`.
pub(crate) fn is_vec_new_callee(callee: &str) -> bool {
    callee == "Vec::new" || (callee.starts_with("Vec<") && callee.ends_with(">::new"))
}

/// Does a module declare its own type named `Vec`? Then `Vec::x` is its own path.
pub(crate) fn owns_vec_type(items: &[crate::ast::Node]) -> bool {
    use crate::ast::Node;
    items.iter().any(|item| match item {
        Node::StructDef { name, .. }
        | Node::EnumDef { name, .. }
        | Node::TypeAlias { name, .. } => name == "Vec",
        _ => false,
    })
}

/// The index of `base[index]` on a dynamic array or slice handle, checked
/// against the length first: `__mind_oob_check(i, vec_len(base))` traps
/// (exit 77) unless `0 <= i < len`, before any address is formed.
#[cfg(feature = "std-surface")]
pub(crate) fn checked_vec_index(
    ir: &mut crate::ir::IRModule,
    base: crate::ir::ValueId,
    index: crate::ir::ValueId,
) -> crate::ir::ValueId {
    use crate::ir::Instr;
    let (len, checked) = (ir.fresh(), ir.fresh());
    ir.instrs
        .push(Instr::legacy_call(len, "vec_len", vec![base]));
    ir.instrs.push(Instr::legacy_call(
        checked,
        "__mind_oob_check",
        vec![index, len],
    ));
    checked
}

/// A call that makes a NEW dynamic array (`vec_zeroed(n)`, `Vec::new()`),
/// unless the program's own fn of that name returns another type.
pub(crate) fn makes_dyn_array(callee: &str, declared: Option<&Option<TypeAnn>>) -> bool {
    (callee == "vec_zeroed" || is_vec_new_callee(callee))
        && declared.is_none_or(|ret| matches!(ret, Some(TypeAnn::Named(n)) if n == "Vec"))
}
