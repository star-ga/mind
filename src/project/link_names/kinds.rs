// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Whether a value is a container (a string, vector, map) or a number, as far as the tree and
//! the declared types say it.

use super::super::AMBIENT_STD;
use super::{LinkNames, Signature, Walk};
use crate::ast::{Literal, Node, TypeAnn};

/// What is known of a type: enough to tell a string or vector from a number.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Unknown,
    Number,
    Container,
    /// A struct or enum of the program or of std.
    Record,
}

impl Kind {
    pub(super) fn of(ty: &TypeAnn) -> Self {
        match ty {
            TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 => Self::Number,
            TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => Self::Number,
            TypeAnn::Ref { target, .. } => Self::of(target),
            TypeAnn::Slice { .. } => Self::Container,
            TypeAnn::Named(name) | TypeAnn::Generic { name, .. } => {
                let name = name.rsplit('.').next().unwrap_or(name).to_lowercase();
                match name.as_str() {
                    "string" | "vec" | "map" | "set" | "array" => Self::Container,
                    "i8" | "i16" | "u8" | "u16" | "u64" | "usize" => Self::Number,
                    _ => Self::Unknown,
                }
            }
            _ => Self::Unknown,
        }
    }

    pub(super) fn of_option(ty: Option<&TypeAnn>) -> Self {
        ty.map_or(Self::Unknown, Self::of)
    }

    /// What a value of the declared kind `self` holds: a string or vector stays one in an
    /// integer.
    pub(super) fn holding(self, value: Self) -> Self {
        match (self, value) {
            (Self::Unknown, _) | (Self::Number, Self::Container) => value,
            _ => self,
        }
    }

    pub(super) fn agrees(self, other: Self) -> bool {
        self == other || self == Self::Unknown || other == Self::Unknown
    }
}

impl LinkNames {
    /// `name` of `std.vec`, `std.map` or `std.string`.
    pub(super) fn ambient(&self, name: &str) -> Option<(String, Signature)> {
        let module = AMBIENT_STD
            .iter()
            .find(|m| super::super::std_signature(m, name).is_some())?;
        super::super::std_signature(module, name).map(|sig| (module.to_string(), sig))
    }
}

impl Walk<'_> {
    /// [`Kind::of`] with the names of the structs and enums.
    pub(super) fn declared_kind(&self, ty: Option<&TypeAnn>) -> Kind {
        match ty {
            Some(TypeAnn::Ref { target, .. }) => self.declared_kind(Some(target)),
            Some(t @ TypeAnn::Named(name)) => {
                let bare = name.rsplit('.').next().unwrap_or(name);
                match Kind::of(t) {
                    Kind::Unknown if self.names.records.contains(bare) => Kind::Record,
                    kind => kind,
                }
            }
            _ => Kind::of_option(ty),
        }
    }

    /// True when `args` write a number, or give a struct or enum, where the std function
    /// `name` of `module` declares a string, vector or map.
    pub(super) fn no_handle(&self, module: &str, name: &str, args: &[Node]) -> bool {
        let signature = super::super::std_signature(module, name);
        signature.is_some_and(|(params, _)| {
            params.iter().zip(args).any(|(p, a)| {
                self.declared_kind(Some(p)) == Kind::Container
                    && (written_number(a) || self.kind(a) == Kind::Record)
            })
        })
    }

    /// What the tree and the declared types say of the value of `node`.
    pub(super) fn kind(&self, node: &Node) -> Kind {
        match node {
            Node::Paren(inner, _) => self.kind(inner),
            Node::Lit(Literal::Str(_), _)
            | Node::ArrayLit { .. }
            | Node::MapLit { .. }
            | Node::SetLit { .. } => Kind::Container,
            Node::Lit(Literal::Int(_) | Literal::Float(_), _) | Node::Neg { .. } => Kind::Number,
            Node::Lit(Literal::Ident(name), _) => {
                self.vars.get(name).copied().unwrap_or(Kind::Unknown)
            }
            Node::StructLit { .. } => Kind::Record,
            Node::Binary { left, .. } => self.kind(left),
            Node::As { expr, ty, .. } => self.declared_kind(Some(ty)).holding(self.kind(expr)),
            Node::FieldAccess { field, .. } => {
                self.declared_kind(self.names.fields.get(field).and_then(Option::as_ref))
            }
            Node::Call { callee, span, .. } => {
                let key = (span.start(), span.end(), callee.clone());
                if let Some(Some((_, sig))) = self.written.get(&key).map(|c| &c.found) {
                    return self.declared_kind(sig.1.as_ref());
                }
                if let Some(kind) = self.own.get(callee) {
                    return *kind;
                }
                let ambient = self.names.ambient(callee);
                self.declared_kind(ambient.as_ref().and_then(|(_, sig)| sig.1.as_ref()))
            }
            _ => Kind::Unknown,
        }
    }
}

/// A number that the program writes: a literal, also negated, cast or in parentheses, or
/// arithmetic of literals.
fn written_number(node: &Node) -> bool {
    match node {
        Node::Lit(Literal::Int(_) | Literal::Float(_), _) => true,
        Node::Paren(inner, _) => written_number(inner),
        Node::As { expr, .. } => written_number(expr),
        Node::Neg { operand, .. } => written_number(operand),
        Node::Binary { left, right, .. } => written_number(left) && written_number(right),
        _ => false,
    }
}
