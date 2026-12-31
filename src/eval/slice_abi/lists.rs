// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `Vec<T>` is the list `array<T>`: both are the record of `std.vec` with elements of the type
//! `T`. The lowering reads one name of it, so each rule of a list (a method, an element, a loop, a
//! literal) counts for both. The source and every message keep the name that the program writes.

use crate::ast::{Module, Node, TypeAnn};
use crate::eval::lower::extract_const_i64;
use crate::eval::narrow_scan::module_mentions_vec;
use crate::eval::struct_resolver::release_0108;
use crate::eval::type_aliases::each_part;
use crate::eval::type_names::each_type;

/// `ty` with each `Vec<T>` in it, at any depth, as `array<T>`. `Vec` alone is the record, and a list
/// of records stays a `Vec` where the lowering knows what release 0.10.8 knew.
pub(crate) fn listed(ty: &TypeAnn) -> TypeAnn {
    let name = |name: String| if name == "Vec" { "array".into() } else { name };
    match each_part(ty.clone(), &|part| listed(&part)) {
        TypeAnn::Generic { name: of, args }
            if args.len() == 1 && (!release_0108::is_on() || release_0108::is_plain(&args[0])) =>
        {
            TypeAnn::Generic {
                name: name(of),
                args,
            }
        }
        TypeAnn::RawPtr { mutable, pointee } => TypeAnn::RawPtr {
            mutable,
            pointee: Box::new(listed(&pointee)),
        },
        ty => ty,
    }
}

/// [`listed`] of each type of a signature, a record or a payload.
pub(crate) fn all(types: &[TypeAnn]) -> Vec<TypeAnn> {
    types.iter().map(listed).collect()
}

/// `module` with one name for a list; `None` when it writes no `Vec<T>`. A module that declares a
/// type `Vec` itself keeps the name, and so does a constant whose elements are numbers: its
/// literal is a fixed array.
pub(crate) fn normalize(module: &Module) -> Option<Module> {
    let own = |item: &Node| {
        matches!(item, Node::StructDef { name, .. } | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. } if name == "Vec")
    };
    if !module_mentions_vec(module) || module.items.iter().any(own) {
        return None;
    }
    let mut out = module.clone();
    out.items.iter_mut().for_each(rename);
    Some(out)
}

/// Is `value` a literal of numbers?
fn is_fixed(value: &Node) -> bool {
    let number = |e: &Node| extract_const_i64(e).is_some();
    matches!(value, Node::ArrayLit { elements, .. } if elements.iter().all(number))
}

fn rename(item: &mut Node) {
    match item {
        Node::TypeAlias { target, .. } => *target = listed(target),
        Node::Block { stmts, .. } => stmts.iter_mut().for_each(rename),
        Node::Const { value, .. } if is_fixed(value) => {}
        item => each_type(item, &listed),
    }
}
