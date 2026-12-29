// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The empty value of a type: `""`, an empty list, `None`, the first variant of an enum, and a
//! record, a tuple or a fixed array of empty parts.

#[cfg(feature = "cross-module-imports")]
use std::collections::BTreeSet;

use super::super::Facts;
use crate::ast::{Literal, Module, Node, Span, StructLitField, TypeAnn};
use crate::eval::lower::fixed_array_struct::struct_field_width;
use crate::eval::type_aliases::{ActiveAliasesGuard, LocalTypeAliases, resolve_active};
use crate::project::std_struct_schema::bundled_struct_schema;

/// The longest fixed array that is written as a literal of empty parts.
const LONGEST: u32 = 4096;

/// What stands at an open end of a type.
pub(super) enum Empty {
    Value(Node),
    /// The 0 of the lowering is right, or nothing here says what the type is.
    Zero,
    /// The type has no empty value.
    Nothing,
}

/// The fields of a record in the order of its declaration.
type Record = Vec<(String, TypeAnn)>;

/// The types that a file sees: its own, those of the other files, and those of std.
pub(super) struct Types<'f, 'a> {
    facts: &'f Facts<'a>,
    _aliases: ActiveAliasesGuard,
}

/// A result that the 0 of the lowering is right for.
pub(super) fn is_zero(ty: &TypeAnn) -> bool {
    let width = |bits: &str| matches!(bits, "8" | "16" | "32" | "64" | "size");
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 | TypeAnn::ScalarF64 => true,
        TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => name.strip_prefix(['i', 'u']).is_some_and(width),
        _ => false,
    }
}

/// The place of a node of the pass, until it goes into the tree.
fn nowhere() -> Span {
    Span::new(0, 0)
}

fn literal(literal: Literal) -> Empty {
    Empty::Value(Node::Lit(literal, nowhere()))
}

impl<'f, 'a> Types<'f, 'a> {
    pub(super) fn of(module: &Module, facts: &'f Facts<'a>) -> Self {
        let _aliases = LocalTypeAliases::new(&module.items).install();
        Self { facts, _aliases }
    }

    pub(super) fn empty(&self, ty: &TypeAnn, params: &[String]) -> Empty {
        match ty {
            TypeAnn::Named(name) if params.contains(name) => Empty::Zero,
            ty => self.value(ty, &mut Vec::new()),
        }
    }

    fn value(&self, ty: &TypeAnn, around: &mut Vec<String>) -> Empty {
        let span = nowhere();
        match resolve_active(ty) {
            TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => literal(Literal::Float(0.0)),
            ty if is_zero(&ty) => literal(Literal::Int(0)),
            TypeAnn::Slice { .. } | TypeAnn::Ref { .. } => Empty::Nothing,
            TypeAnn::Tuple { elements } => {
                let parts = elements.iter().map(|ty| self.part(ty, around));
                let elements: Option<Vec<_>> = parts.collect();
                elements.map_or(Empty::Nothing, |elements| {
                    Empty::Value(Node::Tuple { elements, span })
                })
            }
            TypeAnn::Array { element, length } => match self.part(&element, around) {
                Some(value) if length <= LONGEST => {
                    let elements = vec![value; length as usize];
                    Empty::Value(Node::ArrayLit { elements, span })
                }
                _ => Empty::Nothing,
            },
            TypeAnn::Generic { name, .. } => match name.as_str() {
                _ if self.enum_start(&name).is_some() => self.named(&name, around),
                "Option" => literal(Literal::Ident("None".into())),
                "Result" => Empty::Nothing,
                "array" => Empty::Value(Node::ArrayLit {
                    elements: Vec::new(),
                    span,
                }),
                _ => self.named(&name, around),
            },
            TypeAnn::Named(name) => self.named(&name, around),
            _ => Empty::Zero,
        }
    }

    /// The empty value of a part. A type that nothing here knows gives none.
    fn part(&self, ty: &TypeAnn, around: &mut Vec<String>) -> Option<Node> {
        match self.value(ty, around) {
            Empty::Value(value) => Some(value),
            Empty::Zero | Empty::Nothing => None,
        }
    }

    fn named(&self, name: &str, around: &mut Vec<String>) -> Empty {
        if let Some((variant, payload)) = self.enum_start(name) {
            return match payload {
                true => Empty::Nothing,
                false => literal(Literal::Ident(variant)),
            };
        }
        let fields = self.own_fields(name);
        let fields = match name {
            _ if !fields.is_empty() => fields,
            "String" | "string" => return literal(Literal::Str(String::new())),
            "f32" | "f64" => return literal(Literal::Float(0.0)),
            "Vec" => return new_of_std("vec_new"),
            "Map" => return new_of_std("map_new"),
            _ => match far_fields(name) {
                Some(fields) => fields,
                None => return Empty::Zero,
            },
        };
        // A record in itself has no end.
        if around.iter().any(|outer| outer == name) {
            return Empty::Nothing;
        }
        around.push(name.to_string());
        let given = fields.iter().map(|(field, ty)| {
            Some(StructLitField {
                name: field.clone(),
                value: self.part(ty, around)?,
                span: nowhere(),
            })
        });
        let given: Option<Vec<_>> = given.collect();
        around.pop();
        given.map_or(Empty::Nothing, |fields| {
            Empty::Value(Node::StructLit {
                name: name.to_string(),
                fields,
                span: nowhere(),
            })
        })
    }

    fn own_fields(&self, name: &str) -> Record {
        let fields = self.facts.fields.range((name, "")..);
        let fields = fields.take_while(|((of, _), _)| *of == name);
        fields
            .map(|((_, field), ty)| (field.to_string(), (*ty).clone()))
            .collect()
    }

    /// The path of the first variant of the enum `name`, and whether it holds a payload.
    fn enum_start(&self, name: &str) -> Option<(String, bool)> {
        let own = self.facts.variants.iter().find(|(of, _)| *of == name);
        let own = own.map(|(_, first)| {
            let path = format!("{name}::{}", first.name);
            (path, !first.payload.is_empty())
        });
        own.or_else(|| far_enum(name))
    }
}

/// [`Types::enum_start`] of an enum of another file of the program: the one that the imports give,
/// else the only one with this name (the part of a record can have a type that is not imported).
#[cfg(feature = "cross-module-imports")]
fn far_enum(name: &str) -> Option<(String, bool)> {
    crate::ir::with_global_enums(|all| {
        let registry = &all.qualified;
        let here = crate::qualified_enums::current_module_path().unwrap_or_default();
        let imports = registry.module_imports.get(&here);
        let given = registry.imported_enum_key(name, imports.map_or(&[][..], Vec::as_slice));
        let owner = given.ok().flatten().or_else(|| {
            let named = |owner: &&str| owner.rsplit('.').next() == Some(name) || *owner == name;
            let owners = registry.variant_tags.keys();
            let owners = owners.filter_map(|key| key.rsplit_once("::").map(|(owner, _)| owner));
            let owners: BTreeSet<&str> = owners.filter(named).collect();
            let only = owners.first().filter(|_| owners.len() == 1);
            only.map(|owner| (*owner).to_string())
        })?;
        let head = format!("{owner}::");
        let variants = registry.variant_tags.range(head.clone()..);
        let variants = variants.take_while(|(key, _)| key.starts_with(&head));
        let (first, _) = variants.min_by_key(|(_, tag)| **tag)?;
        let payload = registry.payload_types.get(first);
        Some((
            first.clone(),
            payload.is_some_and(|parts| !parts.is_empty()),
        ))
    })
}

#[cfg(not(feature = "cross-module-imports"))]
fn far_enum(_: &str) -> Option<(String, bool)> {
    None
}

/// The function of std that gives an empty list. Only a program that sees `std` has the type.
fn new_of_std(callee: &str) -> Empty {
    Empty::Value(Node::Call {
        callee: callee.into(),
        args: Vec::new(),
        span: nowhere(),
    })
}

/// The record that `name` means here where the file does not declare it: one of another file of the
/// program, or one of std. A literal of std has a word for each field, so another width has none.
fn far_fields(name: &str) -> Option<Record> {
    let joined = |(names, types): &(Vec<String>, Vec<TypeAnn>)| {
        names.iter().cloned().zip(types.iter().cloned()).collect()
    };
    let of_program = crate::ir::with_global_enums(|all| {
        let here = crate::qualified_enums::current_module_path().unwrap_or_default();
        let key = crate::project::std_struct_schema::meant(all, &here, name);
        let found = all.qualified_structs.get(&key);
        found.or_else(|| all.structs.get(name)).map(joined)
    });
    of_program.or_else(|| {
        let schema = bundled_struct_schema(name)?;
        let words = schema.1.iter().all(|ty| struct_field_width(ty).0 == 8);
        words.then(|| joined(schema))
    })
}
