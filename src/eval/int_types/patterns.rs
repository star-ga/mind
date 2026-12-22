// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that a loop, a field and a pattern give a type, in the typed pass.

use super::Typer;
use super::ty::{Ty, merge, payload};
use crate::ast::{Node, Pattern, TypeAnn};

impl Typer<'_> {
    pub(super) fn loop_body(&mut self, var: &str, ty: Ty, body: &mut [Node]) -> Ty {
        let mark = self.order.len();
        self.bind(var, ty, false);
        self.stmts(body);
        self.close(mark);
        Ty::No
    }

    pub(super) fn field(&self, owner: &Ty, field: &str) -> Ty {
        if let (Ty::Is(TypeAnn::Tuple { elements }), Ok(at)) = (owner, field.parse::<usize>()) {
            return elements.get(at).map_or(Ty::No, |t| Ty::Is(t.clone()));
        }
        let found = owner.name().and_then(|name| self.decls.field(name, field));
        found.map_or(Ty::No, |ty| Ty::Is(self.decls.resolve(&ty)))
    }

    pub(super) fn match_expr(&mut self, node: &mut Node) -> Ty {
        let Node::Match {
            scrutinee, arms, ..
        } = node
        else {
            return Ty::No;
        };
        let of = self.expr(scrutinee);
        let mut value = Ty::Never;
        for arm in arms {
            let mark = self.order.len();
            self.pattern(&arm.pattern, of.clone());
            if let Some(guard) = &mut arm.guard {
                self.expr(guard);
            }
            value = merge(value, self.expr(&mut arm.body));
            self.close(mark);
        }
        value
    }

    /// Bind the names of `pattern`, matched on a value of type `of`.
    pub(super) fn pattern(&mut self, pattern: &Pattern, of: Ty) {
        match pattern {
            Pattern::Ident(name) => self.bind(name, of, false),
            Pattern::Tuple(parts) => {
                let types = match of {
                    Ty::Is(TypeAnn::Tuple { elements }) => elements,
                    _ => Vec::new(),
                };
                for (i, part) in parts.iter().enumerate() {
                    let ty = types.get(i).map_or(Ty::No, |t| Ty::Is(t.clone()));
                    self.pattern(part, ty);
                }
            }
            Pattern::EnumVariant { path, args } => {
                for (i, arg) in args.iter().enumerate() {
                    let ty = match path.rsplit("::").next() {
                        Some("Some" | "Ok") if of.is_sum() => payload(&of, 0),
                        Some("Err") if of.is_sum() => payload(&of, 1),
                        _ => self.payload_of(path, |_, at| at == i),
                    };
                    self.pattern(arg, ty);
                }
            }
            Pattern::EnumStruct { path, fields } => {
                for (field, part) in fields {
                    let ty = self.payload_of(path, |name, _| name == Some(field.as_str()));
                    self.pattern(part, ty);
                }
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    pub(super) fn payload_of(&self, path: &str, pick: impl Fn(Option<&str>, usize) -> bool) -> Ty {
        let Some((types, names)) = self.decls.payload(path) else {
            return Ty::No;
        };
        let at = (0..types.len()).find(|i| pick(names.get(*i).map(String::as_str), *i));
        at.map_or(Ty::No, |i| Ty::Is(self.decls.resolve(&types[i])))
    }
}
