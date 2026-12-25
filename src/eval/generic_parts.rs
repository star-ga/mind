// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type that a part of an argument gives to a type parameter of a generic function.
//!
//! With `fn over<T>(v: array<T>, limit: T)` and an `array<u64>` the literal of `over(v, 5)` is a
//! `u64`: read as an `i64`, the elements compared with their sign.

use super::super::generic_scope::records;
use super::substitute;
use crate::ast::{Literal, Node, TypeAnn};
#[cfg(feature = "std-surface")]
use crate::eval::int_types::generics::meet;
use crate::opt::fold::const_int;

/// Without the std surface no part has a known type, so such a call has no instance.
#[cfg(not(feature = "std-surface"))]
fn meet(_: &TypeAnn, _: &TypeAnn, _: &[String], _: &mut Vec<(&String, TypeAnn)>) {}

/// Read the parts of `arg`, which goes to a parameter of the type `param`, into `held`: each type
/// parameter of `names` that `param` holds, with the type of that part. `false` when the type of
/// a part is not known, or is none that an instance can have.
pub(super) fn read<'a>(
    param: &TypeAnn,
    arg: &Node,
    names: &'a [String],
    type_of: &impl Fn(&Node) -> Option<TypeAnn>,
    held: &mut Vec<(&'a String, TypeAnn)>,
) -> bool {
    let of = |name: &str| names.iter().any(|known| known == name);
    if substitute(param, &|name| of(name).then_some(TypeAnn::ScalarBool)) == *param {
        return true;
    }
    match (param, arg) {
        (_, Node::Paren(inner, _)) => return read(param, inner, names, type_of, held),
        (TypeAnn::Ref { target, .. }, Node::Ref { inner, .. }) => {
            return read(target, inner, names, type_of, held);
        }
        // A literal takes the type of its place, and `None` has no part.
        (TypeAnn::Named(_), Node::Lit(Literal::Int(_), _)) => return true,
        (TypeAnn::Generic { .. }, Node::Lit(Literal::Ident(none), _)) if none == "None" => {
            return true;
        }
        (TypeAnn::Generic { name, args }, Node::ArrayLit { elements, .. }) if name == "array" => {
            return elements
                .iter()
                .all(|part| read(&args[0], part, names, type_of, held));
        }
        (
            TypeAnn::Generic { name, args },
            Node::Call {
                callee,
                args: parts,
                ..
            },
        ) if name == "Option" && callee == "Some" && parts.len() == 1 => {
            return read(&args[0], &parts[0], names, type_of, held);
        }
        _ => {}
    }
    let Some(ty) = type_of(arg) else {
        return false;
    };
    // A handle in an `i64` says nothing of its parts: the other arguments decide, or `bind` does.
    if ty == TypeAnn::ScalarI64 && holds_parts(param) && const_int(arg).is_none() {
        return true;
    }
    let mut given = Vec::new();
    meet(param, &ty, names, &mut given);
    let made = !given.is_empty() && given.iter().all(|(_, ty)| records::concrete(ty));
    held.extend(given);
    made
}

/// Is `ty` a list, a map, a `Vec` or a tuple, which a word holds by its address?
fn holds_parts(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Generic { name, .. } => !matches!(name.as_str(), "Option" | "Result"),
        TypeAnn::Array { .. } | TypeAnn::Tuple { .. } => true,
        _ => false,
    }
}
