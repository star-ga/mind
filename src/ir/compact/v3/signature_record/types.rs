// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! What a type record states. The signature table of a lowering holds under the key of a
//! function what the lowering reads, and under that key with a space behind it, which no
//! name has, what the record of the function holds where the two differ.

use crate::ast::{Param, TypeAnn};
use crate::doc::render_type;
use crate::eval::type_aliases::{resolve_active, resolve_record};

pub(super) type Signature = (Vec<TypeAnn>, Option<TypeAnn>);
pub(super) type Table = std::collections::BTreeMap<String, Signature>;

/// The key of the types that the record of `key` holds.
pub(super) fn wire_key(key: &str) -> String {
    format!("{key} ")
}

/// The element type of each tensor inside of `ty` as its target.
fn elements(ty: TypeAnn) -> TypeAnn {
    let one = |t: Box<TypeAnn>| Box::new(elements(*t));
    let all = |list: Vec<TypeAnn>| list.into_iter().map(elements).collect();
    // The element type is a name; an alias of anything else keeps its own name, which
    // the reader of a record takes.
    let named = |dtype: String| {
        let text = render_type(&resolve_record(&TypeAnn::Named(dtype.clone())));
        let part = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'.';
        if text.bytes().all(part) { text } else { dtype }
    };
    match ty {
        TypeAnn::Tensor {
            dtype,
            dims,
            angle_bracket_form,
        } => TypeAnn::Tensor {
            dtype: named(dtype),
            dims,
            angle_bracket_form,
        },
        TypeAnn::DiffTensor { dtype, dims } => TypeAnn::DiffTensor {
            dtype: named(dtype),
            dims,
        },
        TypeAnn::Slice { mutable, element } => TypeAnn::Slice {
            mutable,
            element: one(element),
        },
        TypeAnn::Array { element, length } => TypeAnn::Array {
            element: one(element),
            length,
        },
        TypeAnn::Ref { mutable, target } => TypeAnn::Ref {
            mutable,
            target: one(target),
        },
        TypeAnn::RawPtr { mutable, pointee } => TypeAnn::RawPtr {
            mutable,
            pointee: one(pointee),
        },
        TypeAnn::Generic { name, args } => TypeAnn::Generic {
            name,
            args: all(args),
        },
        TypeAnn::Tuple { elements: list } => TypeAnn::Tuple {
            elements: all(list),
        },
        TypeAnn::FnPtr { params, ret } => TypeAnn::FnPtr {
            params: all(params),
            ret: ret.map(one),
        },
        TypeAnn::SparseTensor {
            layout,
            element,
            shape,
        } => TypeAnn::SparseTensor {
            layout,
            element: one(element),
            shape,
        },
        other => other,
    }
}

/// Enter the function `key`. The entry that the lowering reads stays the first one, which
/// the signature table of the callees can have made; the record holds the types of the
/// declaration itself. Where two functions have one key, neither gets a record.
pub(super) fn declare(table: &mut Table, key: String, params: &[Param], ret: &Option<TypeAnn>) {
    let wire: Signature = (
        params
            .iter()
            .map(|p| elements(resolve_record(&p.ty)))
            .collect(),
        ret.as_ref().map(|t| elements(resolve_record(t))),
    );
    let lowered = table.entry(key.clone()).or_insert_with(|| {
        (
            params.iter().map(|p| resolve_active(&p.ty)).collect(),
            ret.as_ref().map(resolve_active),
        )
    });
    if *lowered != wire {
        table.insert(wire_key(&key), wire);
    }
}
