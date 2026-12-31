// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The result of a call that is no call of a plain function: a method, a generic function, a
//! constructor of the prelude and the payload that a method takes out.

use super::super::{StructFieldTypes, call_signature, canonical};
use super::types::{Ty, integer, is_handle, qualified};
use super::{Stores, Want};
use crate::ast::{FnDefData, Literal, Node, Span, TypeAnn};
use crate::eval::int_types::OPEN;
use crate::eval::int_types::generics::{HOLE, meet, replace};
use crate::eval::type_aliases::each_name;
use crate::parser::unit_variants::own_type_params::renamed;
use crate::type_checker::{enum_variants_of, scalar_class_of_ann, struct_name_in_scope};

/// The function that `receiver.method(..)` runs, as `eval::traits` names it.
pub(super) fn function(receiver: &Ty, method: &str) -> Option<String> {
    let Ty::Is(mut ty) = receiver.clone() else {
        return None;
    };
    while let TypeAnn::Ref { target, .. } = ty {
        ty = *target;
    }
    let TypeAnn::Named(name) = ty else {
        return None;
    };
    // A string has its own methods in each engine.
    if name.eq_ignore_ascii_case("string") {
        return None;
    }
    let bare = name.rsplit('.').next().unwrap_or(&name).to_lowercase();
    Some(format!("{bare}_{method}"))
}

/// `ty` of the signature of a function of this file with the type parameters `params`. One with the
/// name of a type hides that type, of the file, of an import or of std: it gets a name here that no
/// type has, so that its place takes each value, as the place of any other type parameter. A name
/// that only an alias in `ty` gives is the type.
pub(in super::super) fn in_signature(ty: &TypeAnn, params: &[String]) -> TypeAnn {
    let open = |name: &str| params.iter().any(|param| param == name);
    let hide = |name: &str| open(name).then(|| TypeAnn::Named(format!("<{name}>")));
    let show = |name: &str| {
        let inner = name.strip_prefix('<')?.strip_suffix('>')?;
        (!is_type(inner)).then(|| TypeAnn::Named(inner.to_string()))
    };
    each_name(canonical(&each_name(ty.clone(), &hide)), &show)
}

/// `fd` with a name that no type has for each type parameter that hides a type: the body reads the
/// parameter as its signature does. `None` when none hides one.
pub(super) fn apart(fd: &FnDefData) -> Option<FnDefData> {
    renamed(fd, &is_type)
}

/// Whether `name` alone is a text, or a struct or an enum that the file or the program has:
/// `kind_of` reads a place of that name as one of them.
fn is_type(name: &str) -> bool {
    matches!(name, "string" | "String" | "bytes")
        || enum_variants_of(name).is_some()
        || struct_name_in_scope(name)
        || crate::ir::with_global_enums(|global| global.structs.contains_key(name))
}

/// `ret` with the type parameters of `params` at the types of the arguments. A number without a
/// type gives one only when no other argument does.
pub(super) fn instance(ret: Ty, params: &[TypeAnn], args: &[Ty], fields: &StructFieldTypes) -> Ty {
    let mut names = Vec::new();
    params.iter().for_each(|ty| open(ty, fields, &mut names));
    let Ty::Is(declared) = &ret else {
        return ret;
    };
    let mut given = Vec::new();
    for fixed in [false, true] {
        for (param, ty) in params.iter().zip(args) {
            let ty = ty.clone();
            let ty = if fixed { ty.fixed() } else { ty };
            meet(param, &ty.ann(), &names, &mut given);
        }
    }
    known(replace(declared, &names, &given))
}

/// The type of a part: a part that a literal gives takes the type of its place.
pub(super) fn known(ty: TypeAnn) -> Ty {
    match &ty {
        TypeAnn::Named(name) if name == HOLE => Ty::Unknown,
        TypeAnn::Named(name) if name == OPEN => Ty::Int,
        _ => Ty::Is(ty),
    }
}

/// Whether `name` stands for no type that is declared: in a signature it is a type parameter.
fn is_open(name: &str, fields: &StructFieldTypes) -> bool {
    let ty = TypeAnn::Named(name.to_string());
    scalar_class_of_ann(&ty).is_none()
        && !is_handle(&ty, false, fields)
        && enum_variants_of(name).is_none()
}

/// The type parameters in `ty`.
fn open(ty: &TypeAnn, fields: &StructFieldTypes, names: &mut Vec<String>) {
    match ty {
        TypeAnn::Named(name) if is_open(name, fields) && !names.contains(name) => {
            names.push(name.clone());
        }
        TypeAnn::Array { element: part, .. }
        | TypeAnn::Slice { element: part, .. }
        | TypeAnn::Ref { target: part, .. } => open(part, fields, names),
        TypeAnn::Generic { args: parts, .. } | TypeAnn::Tuple { elements: parts } => {
            parts.iter().for_each(|part| open(part, fields, names));
        }
        _ => {}
    }
}

/// The type of `Some(part)`, `Ok(part)` or `Err(part)`. A literal leaves its part open: another
/// arm gives the type of it, and a name holds an `i64`.
pub(super) fn sum(variant: &str, part: &Ty) -> Ty {
    let hole = TypeAnn::Named(HOLE.to_string());
    let part = match part {
        Ty::Int => TypeAnn::Named(OPEN.to_string()),
        part => part.clone().ann(),
    };
    let (name, args) = match variant {
        "Some" => ("Option", vec![part]),
        "Ok" => ("Result", vec![part, hole]),
        _ => ("Result", vec![hole, part]),
    };
    let name = name.to_string();
    Ty::Is(TypeAnn::Generic { name, args })
}

impl Ty {
    /// The part `at` of an `Option` or a `Result`.
    pub(super) fn payload(&self, at: usize) -> Ty {
        match self {
            Ty::Is(TypeAnn::Generic { name, args }) if matches!(&name[..], "Option" | "Result") => {
                args.get(at).cloned().map_or(Ty::Unknown, known)
            }
            _ => Ty::Unknown,
        }
    }
}

impl Stores<'_> {
    /// The result `found` of a generic call whose `T` only bare numbers give. Such a `T` is not
    /// known: the result is an integer that no `let` wrote, as a name that holds it is. So a
    /// narrower place that holds each of these numbers takes it, with the warning `narrowing`,
    /// and a place that does not hold one keeps the refusal.
    pub(super) fn of_numbers(
        &self,
        (callee, args, span): (&str, &[Node], Span),
        found: Ty,
        want: Option<Want>,
    ) -> Ty {
        let closure = self.bound(callee).is_some() && qualified(callee, span).is_none();
        if closure || found != Ty::Is(TypeAnn::ScalarI64) {
            return found;
        }
        let Some((params, Some(TypeAnn::Named(name)))) = call_signature(callee, span) else {
            return found;
        };
        if params.len() != args.len() || !is_open(&name, self.fields) {
            return found;
        }
        let Some(numbers) = self.bare_numbers(&name, &params, args) else {
            return found;
        };
        // A place that is no integer type, such as the `T` of an outer call, is none.
        match want.and_then(|want| integer(want.ty)) {
            Some(int) => {
                let top = 1i128 << (int.bits - u32::from(int.signed));
                let low = if int.signed { -top } else { 0 };
                let held = numbers.iter().all(|n| (low..top).contains(&i128::from(*n)));
                if held { found.free() } else { found }
            }
            None => found.free(),
        }
    }

    /// The arguments that give `name`, when each of them is a bare number.
    fn bare_numbers(&self, name: &str, params: &[TypeAnn], args: &[Node]) -> Option<Vec<i64>> {
        let mut numbers = Vec::new();
        for (param, arg) in params.iter().zip(args) {
            let mut names = Vec::new();
            open(param, self.fields, &mut names);
            if names.iter().any(|open| open == name) {
                if !matches!(param, TypeAnn::Named(own) if own == name) {
                    return None;
                }
                numbers.push(self.bare_number(arg)?);
            }
        }
        (!numbers.is_empty()).then_some(numbers)
    }

    /// The value of a number as it is written; `true` and a literal above `i64::MAX` are none.
    pub(super) fn bare_number(&self, node: &Node) -> Option<i64> {
        match node {
            Node::Paren(inner, _) => self.bare_number(inner),
            Node::Neg { operand, .. } => self.bare_number(operand)?.checked_neg(),
            Node::Lit(Literal::Int(n), span) => {
                let text = self.src.get(span.start()..)?;
                let written = text.starts_with(|c: char| c.is_ascii_digit());
                (written && *n >= 0).then_some(*n)
            }
            _ => None,
        }
    }
}
