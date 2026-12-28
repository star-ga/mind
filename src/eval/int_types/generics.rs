// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type parameters of a generic function at the argument types of one call.
//!
//! A parameter of type `T`, `array<T>` or `Option<T>` gives `T`. An argument that is a plain
//! literal gives it only when no other argument does.

pub(crate) use super::ty::HOLE;
use super::ty::{OPEN, Ty};
use super::{Declared, Typer};
use crate::ast::TypeAnn;
use crate::eval::lower::generic_instance::substitute;

pub(crate) type Given<'a> = Vec<(&'a String, TypeAnn)>;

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

/// Each name of `names` in `param` gets the part of `ty` that stands there.
pub(crate) fn meet<'a>(param: &TypeAnn, ty: &TypeAnn, names: &'a [String], found: &mut Given<'a>) {
    match (param, ty) {
        (_, TypeAnn::Named(part)) if part == HOLE || part == OPEN => {}
        (TypeAnn::Named(name), _) => {
            if let Some(name) = names.iter().find(|known| *known == name) {
                if found.iter().all(|(known, _)| *known != name) {
                    found.push((name, ty.clone()));
                }
            }
        }
        (TypeAnn::Ref { target, .. }, _) => meet(target, ty, names, found),
        // An array literal has the type `array<T>` where a `[T; N]` is wanted.
        (TypeAnn::Array { element, .. }, TypeAnn::Generic { name, args }) if name == "array" => {
            if let [of] = args.as_slice() {
                meet(element, of, names, found);
            }
        }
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

impl Typer<'_> {
    /// The place of an argument of `found`: a hole stands for `T`, so a later look at the place
    /// finds no alias `T` of this file.
    pub(super) fn argument_place(&self, found: &Declared, ty: &TypeAnn) -> TypeAnn {
        replace(&self.parameter_type(found, ty), &found.type_params, &vec![])
    }
}

/// `ty` with each type parameter of `names` replaced by its type, or by a hole without one.
pub(crate) fn replace(ty: &TypeAnn, names: &[String], given: &Given) -> TypeAnn {
    substitute(ty, &|name| {
        let hole = names.iter().any(|known| known == name);
        let found = given.iter().find(|(known, _)| *known == name);
        hole.then(|| found.map_or_else(|| TypeAnn::Named(HOLE.to_string()), |(_, ty)| ty.clone()))
    })
}
