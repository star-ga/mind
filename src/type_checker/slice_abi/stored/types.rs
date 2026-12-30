// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a value as its declarations give it, and which place cannot hold it.

#[cfg(feature = "cross-module-imports")]
use super::super::aliases::canonical_in_owner;
use super::super::aliases::{const_record, int_width_of_ann};
use super::super::{NARROW_ELEMENT_ASSIGN_CODE, StructFieldTypes, canonical, provenance};
use super::generic::known;
use crate::ast::{Literal, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::{NARROWING_CODE, SIGN_CHANGE_CODE};
use crate::eval::int_types;
pub(super) use crate::eval::int_types::above_i64;
use crate::eval::int_types::generics::HOLE;
use crate::type_checker::qualified_enums::variant_payload_of;
use crate::type_checker::{
    ScalarClass, TYPE_ERR_CODE, enum_variants_of, scalar_class_of_ann, split_enum_variant_path,
};

/// The type of a value.
#[derive(Clone, PartialEq)]
pub(super) enum Ty {
    /// No declaration decides it: the value is admitted everywhere.
    Unknown,
    /// The way ends before there is a value.
    Never,
    /// A constant without a written type: its place gives the type.
    Int,
    /// `Int` with a literal above `i64::MAX` in it: what a name of it holds, no type says.
    High,
    /// A float literal: its place gives the width.
    Float,
    Is(TypeAnn),
    /// An integer type that no `let` wrote: a narrower place takes it with a warning.
    Free(TypeAnn),
}

/// The two sum types of the prelude, with a payload that is not known here.
fn prelude_sum(name: &str) -> Option<TypeAnn> {
    let owner = match name {
        "Some" | "None" => "Option",
        "Ok" | "Err" => "Result",
        _ => return None,
    };
    let args = vec![TypeAnn::Named(HOLE.to_string())];
    Some(TypeAnn::Generic {
        name: owner.to_string(),
        args,
    })
}

/// The payload types and the enum of the variant `path`. The payload of an enum from another
/// module is written in the scope of that module, so it is not read here.
pub(super) fn variant_types(path: &str) -> Option<(Vec<TypeAnn>, Ty)> {
    if let Some(sum) = prelude_sum(path) {
        return Some((Vec::new(), Ty::Is(sum)));
    }
    let (owner, variant) = split_enum_variant_path(path)?;
    enum_variants_of(&owner)?;
    let payload = variant_payload_of(&owner, &variant)?;
    Some((
        payload.iter().map(canonical).collect(),
        Ty::Is(TypeAnn::Named(owner)),
    ))
}

/// The type of `lib.K`, which the parser folds to `K`: its module decides, whatever a name in
/// scope is. `None` for a name without a module.
#[cfg(feature = "cross-module-imports")]
pub(super) fn qualified(name: &str, span: Span) -> Option<Ty> {
    let owner = crate::project::active_module_table::qualified_owner(span)?;
    let types = crate::qualified_enums::imported_const_declared_types(name);
    let found = types
        .iter()
        .find(|(module, _)| Some(module) == owner.as_ref());
    Some(found.map_or(Ty::Unknown, |(module, ty)| {
        Ty::Is(canonical_in_owner(ty, module))
    }))
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn qualified(_name: &str, _span: Span) -> Option<Ty> {
    None
}

/// The type of a literal or name. `bound` answers for the names in scope.
pub(super) fn literal(literal: &Literal, span: Span, bound: impl Fn(&str) -> Option<Ty>) -> Ty {
    match literal {
        Literal::Int(n) if *n < 0 => Ty::High,
        Literal::Int(_) => Ty::Int,
        Literal::Float(_) => Ty::Float,
        Literal::Str(_) => Ty::Is(TypeAnn::Named("string".to_string())),
        Literal::Ident(name) => qualified(name, span)
            .or_else(|| bound(name))
            .or_else(|| constant(name))
            .or_else(|| variant_types(name).map(|(_, owner)| owner))
            .unwrap_or(Ty::Unknown),
    }
}

/// The value of a module constant without a written type.
pub(super) fn const_value(name: &str) -> Option<Node> {
    let (declared, value) = const_record(name, 0)?;
    declared.is_empty().then_some(value)
}

/// The type of a module constant; one without a written type has the type of its value.
fn constant(name: &str) -> Option<Ty> {
    let (declared, value) = const_record(name, 0)?;
    if let [first, rest @ ..] = declared.as_slice() {
        let one = rest.iter().all(|ty| provenance::same_type(ty, first));
        return Some(if one {
            Ty::Is(first.clone())
        } else {
            Ty::Unknown
        });
    }
    let mut value = &value;
    while let Node::Paren(inner, _) | Node::Neg { operand: inner, .. } = value {
        value = inner;
    }
    Some(match value {
        Node::Lit(found, span) => literal(found, *span, |_| Some(Ty::Unknown)),
        Node::As { ty, .. } => Ty::Is(canonical(ty)),
        _ => Ty::Unknown,
    })
}

/// Give each name and literal of `pattern`, matched on a value of the type `of`, with its type.
pub(super) fn pattern(pattern_: &Pattern, of: Ty, leaf: &mut dyn FnMut(&Pattern, Ty)) {
    match pattern_ {
        // `None` is a variant and binds no name: a `None` in the arm has the type of its own place.
        Pattern::Ident(name) if name == "None" => {}
        Pattern::Ident(_) | Pattern::Literal(_) => leaf(pattern_, of),
        Pattern::Tuple(parts) => {
            for (at, part) in parts.iter().enumerate() {
                pattern(part, of.part(at), leaf);
            }
        }
        Pattern::EnumVariant { path, args } => {
            let payload = match (prelude_sum(path), &of) {
                (Some(_), Ty::Is(TypeAnn::Generic { args, .. })) if path == "Err" => {
                    args.get(1).cloned().into_iter().collect()
                }
                (Some(_), Ty::Is(TypeAnn::Generic { args, .. })) => args.clone(),
                (Some(_), _) => Vec::new(),
                (None, _) => variant_types(path).map_or(Vec::new(), |(payload, _)| payload),
            };
            for (at, arg) in args.iter().enumerate() {
                let ty = payload.get(at).cloned().map_or(Ty::Unknown, known);
                pattern(arg, ty, leaf);
            }
        }
        Pattern::EnumStruct { fields, .. } => {
            for (_, part) in fields {
                pattern(part, Ty::Unknown, leaf);
            }
        }
        Pattern::Wildcard => {}
    }
}

/// The element type of a list type, also behind a borrow.
pub(super) fn element_of(ty: &TypeAnn) -> Option<TypeAnn> {
    match ty {
        TypeAnn::Generic { name, args } if name == "Vec" => args.first().cloned(),
        TypeAnn::Ref { target, .. } => element_of(target),
        _ => provenance::indexed_type_from_ann(ty),
    }
}

impl Ty {
    pub(super) fn u64() -> Ty {
        Ty::Is(TypeAnn::Named("u64".to_string()))
    }

    /// The type that a name without a written type gets from this value.
    pub(super) fn fixed(self) -> Ty {
        match self {
            Ty::Int => Ty::Is(TypeAnn::ScalarI64),
            Ty::Float => Ty::Is(TypeAnn::ScalarF64),
            Ty::High | Ty::Never => Ty::Unknown,
            Ty::Is(ty) => Ty::Is(int_types::Ty::Is(ty).or_i64().ann()),
            other => other,
        }
    }

    pub(super) fn ann(self) -> TypeAnn {
        match self {
            Ty::Is(ty) | Ty::Free(ty) => ty,
            _ => TypeAnn::Named(HOLE.to_string()),
        }
    }

    /// The type of an array literal with elements of the type `all`.
    pub(super) fn list(all: Option<Ty>) -> Ty {
        Ty::Is(TypeAnn::Slice {
            mutable: false,
            element: Box::new(all.unwrap_or(Ty::Unknown).fixed().ann()),
        })
    }

    pub(super) fn part(&self, at: usize) -> Ty {
        match self {
            Ty::Is(TypeAnn::Tuple { elements }) => {
                elements.get(at).cloned().map_or(Ty::Unknown, known)
            }
            _ => Ty::Unknown,
        }
    }

    pub(super) fn element(&self) -> Ty {
        match self {
            Ty::Is(ty) => element_of(ty).map_or(Ty::Unknown, known),
            _ => Ty::Unknown,
        }
    }

    pub(super) fn field(&self, field: &str, fields: &StructFieldTypes) -> Ty {
        if let Ok(at) = field.parse::<usize>() {
            return self.part(at);
        }
        match self {
            Ty::Is(ty) => provenance::declared_field(fields, ty, field).map_or(Ty::Unknown, Ty::Is),
            _ => Ty::Unknown,
        }
    }

    fn is_text(&self) -> bool {
        matches!(self, Ty::Is(TypeAnn::Named(name)) if name == "string" || name == "String")
    }

    /// The result of a method of a text, a list, an `Option` or a `Result`.
    pub(super) fn method(&self, method: &str, args: usize) -> Ty {
        let element = self.element();
        match (method, args) {
            ("unwrap", 0) | ("unwrap_or" | "expect", 1) => self.payload(0),
            ("unwrap_err", 0) => self.payload(1),
            ("get", 1) => match self {
                Ty::Is(TypeAnn::Generic { name, args }) if name == "map" => {
                    args.get(1).cloned().map_or(Ty::Unknown, Ty::Is)
                }
                _ => element,
            },
            // It had no type before: a narrower place warns.
            ("pop" | "last", 0) => element.free(),
            ("len" | "length", 0) if element != Ty::Unknown => Ty::Is(TypeAnn::ScalarI64),
            ("len", 0) if self.is_text() => Ty::Is(TypeAnn::ScalarI64),
            _ => Ty::Unknown,
        }
    }
}

pub(super) fn is_float(ty: &TypeAnn) -> bool {
    scalar_class_of_ann(ty) == Some(ScalarClass::Float)
}

/// An integer type.
#[derive(Clone, Copy, PartialEq)]
pub(super) struct Integer {
    pub(super) bits: u32,
    pub(super) signed: bool,
}

pub(super) fn integer(ty: &TypeAnn) -> Option<Integer> {
    let bits = int_width_of_ann(ty)?;
    let signed = match ty {
        TypeAnn::ScalarU32 => false,
        TypeAnn::Named(name) => name.starts_with('i'),
        _ => true,
    };
    Some(Integer { bits, signed })
}

impl Integer {
    /// Whether this type holds each value of `other`.
    pub(super) fn holds(self, other: Integer) -> bool {
        self == other || self.bits > other.bits && (self.signed || !other.signed)
    }
}

/// Why an integer does not fit a place that does not hold each value of its type.
pub(super) const COULD_CHANGE: &str = "a value could change; write the cast";

/// Why a value does not fit.
pub(super) struct Fault {
    pub(super) code: &'static str,
    pub(super) found: String,
    pub(super) reason: &'static str,
}

/// Why a value of the type `found` does not fit a place of the type `want`. A text, a struct or
/// another aggregate is judged in an array element only.
pub(super) fn fault(
    want: &TypeAnn,
    found: &Ty,
    element: bool,
    fields: &StructFieldTypes,
) -> Option<Fault> {
    let place = integer(want)?;
    let ty = match found {
        Ty::Is(ty) | Ty::Free(ty) => ty,
        Ty::Float => &TypeAnn::ScalarF64,
        Ty::Unknown | Ty::Never | Ty::Int | Ty::High => return None,
    };
    let narrow = place.bits < 32;
    let (code, reason) = match integer(ty) {
        Some(value) if place.holds(value) => return None,
        // As wide, with the other sign: the place keeps each bit, so it is a warning for now.
        Some(value) if value.bits == place.bits => (SIGN_CHANGE_CODE, "the sign changes"),
        Some(value) if matches!(found, Ty::Free(_)) && place.bits < value.bits => (
            NARROWING_CODE,
            "no `let` wrote this type, and a value that does not fit is cut",
        ),
        Some(_) => (TYPE_ERR_CODE, COULD_CHANGE),
        None if element && (is_float(ty) || is_handle(ty, narrow, fields)) => {
            let code = if narrow {
                NARROW_ELEMENT_ASSIGN_CODE
            } else {
                TYPE_ERR_CODE
            };
            (code, "it is no integer")
        }
        None => return None,
    };
    Some(Fault {
        code,
        found: crate::doc::render_type(ty),
        reason,
    })
}

pub(super) fn is_list(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Generic { name, .. }
        if matches!(name.as_str(), "array" | "Vec" | "map" | "set"))
}

/// The intrinsics that give the address of raw memory, not a list.
const RAW: [&str; 2] = ["__mind_alloc", "__mind_vec_zeroed"];

/// Whether `value` is a raw address. An `i64` in general can carry the handle of a list, so its
/// type decides nothing.
pub(super) fn is_raw(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => is_raw(inner),
        Node::Call { callee, .. } => RAW.contains(&callee.as_str()),
        _ => false,
    }
}

/// Whether a value of the type `ty` travels as an address. A pointer is an address that the
/// program wrote itself: a 64-bit element keeps it whole.
pub(super) fn is_handle(ty: &TypeAnn, narrow: bool, fields: &StructFieldTypes) -> bool {
    match ty {
        TypeAnn::Named(name) => {
            matches!(name.as_str(), "string" | "String")
                || fields.keys().any(|(owner, _)| owner == name)
                || enum_variants_of(name).is_some_and(|variants| {
                    variants.iter().any(|variant| {
                        variant_payload_of(name, variant).is_some_and(|types| !types.is_empty())
                    })
                })
        }
        TypeAnn::Ref { .. } | TypeAnn::RawPtr { .. } | TypeAnn::FnPtr { .. } => narrow,
        TypeAnn::Generic { .. }
        | TypeAnn::Array { .. }
        | TypeAnn::Slice { .. }
        | TypeAnn::Tuple { .. }
        | TypeAnn::Tensor { .. }
        | TypeAnn::DiffTensor { .. }
        | TypeAnn::SparseTensor { .. } => true,
        _ => false,
    }
}
