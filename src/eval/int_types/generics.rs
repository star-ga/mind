// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type parameters of a generic function at the argument types of one call.
//!
//! A parameter of type `T`, `array<T>` or `Option<T>` gives `T`. An argument that is a plain
//! literal gives it only when no other argument does.

use super::ty::{HOLE, OPEN, Ty};
use crate::ast::TypeAnn;

pub(super) type Given<'a> = Vec<(&'a String, TypeAnn)>;

pub(super) fn given<'a>(names: &'a [String], params: &[TypeAnn], types: &[Ty]) -> Given<'a> {
    let mut found = Vec::new();
    for literal in [false, true] {
        for (param, ty) in params.iter().zip(types) {
            let ty = ty.clone();
            let ty = if literal { ty.or_i64() } else { ty };
            meet(param, &ty.ann(), names, &mut found);
        }
    }
    found
}

fn meet<'a>(param: &TypeAnn, ty: &TypeAnn, names: &'a [String], found: &mut Given<'a>) {
    match (param, ty) {
        (_, TypeAnn::Named(part)) if part == HOLE || part == OPEN => {}
        (TypeAnn::Named(name), _) => {
            if let Some(name) = names.iter().find(|known| *known == name)
                && found.iter().all(|(known, _)| *known != name)
            {
                found.push((name, ty.clone()));
            }
        }
        (TypeAnn::Ref { target, .. }, _) => meet(target, ty, names, found),
        (_, TypeAnn::Ref { target, .. }) => meet(param, target, names, found),
        (
            TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. },
            TypeAnn::Array { element: of, .. } | TypeAnn::Slice { element: of, .. },
        ) => meet(element, of, names, found),
        (
            TypeAnn::Generic { name, args },
            TypeAnn::Generic {
                name: other,
                args: of,
            },
        ) if name == other => {
            args.iter()
                .zip(of)
                .for_each(|(param, ty)| meet(param, ty, names, found));
        }
        (TypeAnn::Tuple { elements }, TypeAnn::Tuple { elements: of }) => {
            elements
                .iter()
                .zip(of)
                .for_each(|(param, ty)| meet(param, ty, names, found));
        }
        _ => {}
    }
}

/// `ty` with each type parameter of `names` replaced by its type, or by a hole without one.
pub(super) fn replace(ty: &TypeAnn, names: &[String], given: &Given) -> TypeAnn {
    let of = |ty: &TypeAnn| replace(ty, names, given);
    let mut out = ty.clone();
    match &mut out {
        TypeAnn::Named(name) if names.contains(name) => {
            let found = given.iter().find(|(known, _)| *known == name);
            out = found.map_or_else(|| TypeAnn::Named(HOLE.to_string()), |(_, ty)| ty.clone());
        }
        TypeAnn::Array { element: part, .. }
        | TypeAnn::Slice { element: part, .. }
        | TypeAnn::Ref { target: part, .. } => **part = of(part),
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter_mut().for_each(|part| *part = of(part));
        }
        _ => {}
    }
    out
}
