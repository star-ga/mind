// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The symbolic shape dimensions that a type annotation declares.

use std::collections::BTreeSet;

use crate::ast::TypeAnn;

/// Insert a tensor dim string into `out` iff it is a symbolic identifier (not a
/// numeric literal and not the empty scalar-shape marker).
pub(super) fn add_shape_dim_str(dim: &str, out: &mut BTreeSet<String>) {
    // A numeric dim is a literal extent, not an identifier.
    let number = |d: &str| d.bytes().all(|b| b.is_ascii_digit());
    if number(dim) {
        return;
    }
    let d = dim.trim();
    if number(d) {
        return;
    }
    out.insert(d.to_string());
}

/// Collect the symbolic shape-dimension identifiers declared in a type
/// annotation into `out`. A tensor type's `dims` are raw strings: a numeric
/// dim (`32`, `800`, `[]`) is a literal, while a non-numeric dim (`batch`,
/// `N`) is a symbolic shape variable that is in scope throughout the function
/// body wherever that shape is referenced (e.g. `reshape(x, [batch, 800])`).
/// We recurse through compound annotations (`Slice`/`Ref`/`Array`/`Tuple`/
/// `Generic`/`FnPtr`/`RawPtr`/`SparseTensor`) so a shape var nested inside,
/// say, a `Vec<tensor<f32[N]>>` parameter is also pre-bound. This only ever
/// ADDS resolvable names, so it can never produce a false positive.
pub fn collect_shape_vars(ty: &TypeAnn, out: &mut BTreeSet<String>) {
    match ty {
        TypeAnn::Tensor { dims, .. } | TypeAnn::DiffTensor { dims, .. } => {
            for d in dims {
                add_shape_dim_str(d, out);
            }
        }
        TypeAnn::SparseTensor { element, shape, .. } => {
            collect_shape_vars(element, out);
            for sd in shape {
                if let crate::types::ShapeDim::Sym(s) = sd {
                    out.insert((*s).to_string());
                }
            }
        }
        TypeAnn::Slice { element, .. } => collect_shape_vars(element, out),
        TypeAnn::Array { element, .. } => collect_shape_vars(element, out),
        TypeAnn::Ref { target, .. } => collect_shape_vars(target, out),
        TypeAnn::RawPtr { pointee, .. } => collect_shape_vars(pointee, out),
        TypeAnn::Tuple { elements } => {
            for e in elements {
                collect_shape_vars(e, out);
            }
        }
        TypeAnn::Generic { args, .. } => {
            for a in args {
                collect_shape_vars(a, out);
            }
        }
        TypeAnn::FnPtr { params, ret } => {
            for p in params {
                collect_shape_vars(p, out);
            }
            if let Some(r) = ret {
                collect_shape_vars(r, out);
            }
        }
        // A user-named annotation can be a *type alias for a shape variable*:
        // `type N = u32` then `fn f(x: [i64; N]) -> i64 { reshape(x, [N]) }`
        // parses the dim/extent `N` as `Named("N")`, and that same `N` is read
        // in the body. Pre-bind the name so the body reference resolves instead
        // of false-positiving E2002. This only ADDS a resolvable name: when the
        // name is instead a real struct/enum/alias type it is ALREADY a module
        // decl-name (so the union is unchanged), and a never-referenced type
        // name in the set is harmless — so this can never produce a false
        // positive, matching the rest of this collector's contract.
        TypeAnn::Named(name) => {
            out.insert(name.clone());
        }
        // Scalars carry no shape dimensions.
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool
        | TypeAnn::ScalarU32 => {}
    }
}

/// True ONLY for the dtype/shape-LITERAL tensor builtins — those whose leading
/// `Node::Call` argument is a bare dtype identifier (`f32`, `f64`, …) rather
/// than a value expression (`tensor.zeros(f32, (..))`). We must not descend into
/// these args as references: `f32` is not a resolvable variable, so walking it
/// would false-positive E2002.
///
/// CRIT — missed diagnostic: this used to return `true` for ALL `tensor.*`
/// callees, so the resolver skipped the value arguments of *every* tensor
/// builtin (e.g. `tensor.sum(x, undefined_var)`) and an undefined identifier
/// inside them was never reported. The skip is now scoped to exactly the
/// dtype-literal constructors; all other `tensor.*` generic calls have their
/// value arguments walked, so undefined idents are caught (E2002).
///
/// `tensor.rand` parses to a dedicated `Node::CallTensorRand` leaf and never
/// reaches this generic-call path, but it is listed for documentation /
/// forward-compatibility (if it ever falls back to a generic call its first
/// arg is still a dtype literal). Likewise `tensor.full` is reserved for the
/// same `(dtype, shape, fill)` constructor shape.
pub(super) fn is_dtype_literal_builtin(callee: &str) -> bool {
    matches!(
        callee,
        "tensor.zeros" | "tensor.ones" | "tensor.full" | "tensor.rand"
    )
}
