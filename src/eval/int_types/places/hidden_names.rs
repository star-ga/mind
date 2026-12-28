// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The name of a payload hides the constant of that name.
//!
//! The lowering keeps no type for the name in `Some(row)`, and a method on a name without a type
//! reads the constant `row`. Where a list, a map or a set is the constant, the arm gets
//! `let row: T = row;` with the type of the payload; a payload of no known type is refused.

use super::super::ty::{HOLE, OPEN, Ty};
use super::super::vec_element::collection_kind;
use super::super::{Engine, Typer};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::eval::sum_methods::prelude_variant;

/// The names of the payloads of `Some`, `Ok` and `Err` in `pattern`.
fn payloads<'p>(pattern: &'p Pattern, inside: bool, out: &mut Vec<&'p str>) {
    match pattern {
        Pattern::Ident(name) if inside => out.push(name),
        Pattern::EnumVariant { path, args } => {
            let inside = prelude_variant(path).is_some();
            args.iter().for_each(|part| payloads(part, inside, out));
        }
        Pattern::Tuple(parts) => parts.iter().for_each(|part| payloads(part, inside, out)),
        Pattern::EnumStruct { fields, .. } => {
            fields
                .iter()
                .for_each(|(_, part)| payloads(part, false, out));
        }
        _ => {}
    }
}

/// Is a part of `ty` not known?
fn open(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Named(name) => name == HOLE || name == OPEN,
        TypeAnn::Generic { args, .. } => args.iter().any(open),
        TypeAnn::Tuple { elements } => elements.iter().any(open),
        TypeAnn::Array { element, .. } => open(element),
        _ => false,
    }
}

impl Typer<'_> {
    /// Write the type of each name of `arm` that hides such a constant, and bind it so.
    pub(in super::super) fn hide_constants(&mut self, arm: &mut MatchArm) {
        if self.engine != Engine::Lowering {
            return;
        }
        let mut names = Vec::new();
        payloads(&arm.pattern, false, &mut names);
        let constant = |name: &&str| {
            let found = self.decls.constant(name, Span::new(0, 0));
            found.is_some_and(|ty| collection_kind(&Ty::Is(ty)).is_some())
        };
        names.retain(constant);
        let names: Vec<String> = names.into_iter().map(str::to_string).collect();
        for name in names {
            let span = arm.body.span();
            let ty = self.bound(&name).map_or(Ty::No, |bound| bound.ty.clone());
            let Some(ty) = Some(ty.or_i64().ann()).filter(|ty| !open(ty)) else {
                let what = "name of a payload that a constant has too, and whose type is not known: rename it";
                self.decls.refuse(span, what);
                return;
            };
            let own = || Node::Let {
                name: name.clone(),
                mutable: false,
                ann: Some(ty.clone()),
                value: Box::new(Node::Lit(Literal::Ident(name.clone()), span)),
                span,
            };
            for part in arm.guard.iter_mut().chain([&mut arm.body]) {
                let zero = Node::Lit(Literal::Int(0), span);
                match part {
                    Node::Block { stmts, .. } => stmts.insert(0, own()),
                    part => {
                        let value = std::mem::replace(part, zero);
                        let stmts = vec![own(), value];
                        *part = Node::Block { stmts, span };
                    }
                }
            }
            self.changed = true;
        }
    }
}
