// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The type of a form where a line of the file declares it.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::names::Held;
use super::super::read::part_of;
use super::Values;
use crate::ast::{FnDefData, Literal, Node, TypeAnn};
use crate::eval::lower::collection_result::method_of_record;

/// Is the function `name` of the `impl` of `owner` (`""` with none) the method `method` of a record?
pub(super) fn is_method(owner: &str, name: &str, defs: &[&FnDefData], method: &str) -> bool {
    let first = defs.iter().find_map(|def| def.params.first());
    match owner.is_empty() {
        true => method_of_record(name, first.map(|param| &param.ty), method),
        false => name == method,
    }
}

/// The declared type of a call of the one function `defs`.
fn result(defs: &[&FnDefData]) -> Option<TypeAnn> {
    match defs {
        [def] if def.type_params.is_empty() => def.ret_type.clone(),
        _ => None,
    }
}

impl<'f, 'a: 'f> Values<'f, 'a> {
    /// The type of `node` where a line declares it.
    pub(super) fn ty(&self, node: &'f Node) -> Option<TypeAnn> {
        match node {
            Node::Paren(inner, _) => self.ty(inner),
            Node::As { ty, .. } => Some(ty.clone()),
            Node::StructLit { name, .. } => Some(TypeAnn::Named(name.clone())),
            Node::Lit(Literal::Ident(name), _) => match self.names.at(node) {
                Some(at) => match self.names.held(at) {
                    Held::Typed(ty) => Some(ty.clone()),
                    Held::Value(value) => self.ty(value),
                    Held::Part(of, at) => part_of(self.facts, &self.ty(of)?, at).cloned(),
                    Held::Count(..) | Held::Unseen => None,
                },
                None => match self.consts.get(name.as_str())? {
                    Node::Const { ty, .. } => ty.clone(),
                    _ => None,
                },
            },
            Node::Call { callee, .. } => result(self.facts.fns.get(&("", callee.as_str()))?),
            Node::MethodCall {
                receiver, method, ..
            } => result(&self.own(&self.ty(receiver)?, method)?.1),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let of = self.ty(receiver)?;
                match self.facts.resolve(&of) {
                    TypeAnn::Named(of) => {
                        let of = self.facts.fields.get(&(of.as_str(), field.as_str()));
                        of.map(|ty| (*ty).clone())
                    }
                    of => part_of(self.facts, of, field.parse().ok()?).cloned(),
                }
            }
            Node::IndexAccess { receiver, .. } => {
                part_of(self.facts, &self.ty(receiver)?, 0).cloned()
            }
            _ => None,
        }
    }

    /// The functions of the file that are the method `method` of the record `of`, with the name of
    /// their calls: `fn k` of an `impl`, or the function `s_k` of the record `S`.
    pub(super) fn own(&self, of: &TypeAnn, method: &str) -> Option<(String, Vec<&'a FnDefData>)> {
        let TypeAnn::Named(of) = self.facts.resolve(of) else {
            return None;
        };
        let of = of.to_lowercase();
        let key = format!("{of}_{method}");
        let own = self.facts.fns.iter().filter(|((owner, name), defs)| {
            let is_it = match owner.is_empty() {
                true => *name == key,
                false => owner.to_lowercase() == of,
            };
            is_it && is_method(owner, name, defs, method)
        });
        let own: Vec<_> = own.flat_map(|(_, defs)| defs).copied().collect();
        (!own.is_empty()).then_some((key, own))
    }
}
