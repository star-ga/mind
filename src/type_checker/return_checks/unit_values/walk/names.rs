// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names in scope and what each one stands for.

use super::super::End;
use super::{NOTHING, Walk};
use crate::ast::{ClosureData, Literal, Node, Pattern, Span, TypeAnn};

/// What a name in scope stands for.
#[derive(Clone, Copy)]
pub(super) enum Local<'a> {
    Typed(&'a TypeAnn),
    /// A value of this struct.
    Of(&'a str),
    Closure(&'a ClosureData),
    /// Unit, bound with no written type by the form at this position.
    Form(Span),
    /// The unit value of a plain call.
    Unit,
    /// The unit value of a plain call, and an assignment in a branch came after it.
    Assigned,
    Other,
}

impl<'a> Walk<'a, '_> {
    pub(super) fn local(&self, name: &str) -> Option<Local<'a>> {
        let mut inner_first = self.names.iter().rev();
        inner_first.find(|(n, _)| *n == name).map(|(_, l)| *l)
    }

    /// Is `name` bound to unit?
    pub(super) fn is_unit(&self, name: &str) -> bool {
        match self.local(name) {
            Some(Local::Form(_) | Local::Unit | Local::Assigned) => true,
            Some(Local::Typed(ann)) => !self.facts.has_value(ann),
            _ => false,
        }
    }

    /// The name at `at` got a value. In the list that binds it, it has one from here on; an
    /// assignment in a branch says less.
    pub(super) fn assigned(&mut self, at: usize) {
        let here = at >= self.scope;
        let local = &mut self.names[at].1;
        match local {
            Local::Form(_) | Local::Unit | Local::Assigned if here => *local = Local::Other,
            Local::Unit => *local = Local::Assigned,
            _ => {}
        }
    }

    /// The names that `pattern` binds hide the names around it.
    pub(super) fn bind_pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::Ident(name) => self.names.push((name, Local::Other)),
            Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
                args.iter().for_each(|p| self.bind_pattern(p));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, p)| self.bind_pattern(p));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// Visit `value` and bind `name`, which has no written type, to it.
    pub(super) fn bind(&mut self, name: &'a str, value: &'a Node) {
        let local = match (self.visit(value, NOTHING), value) {
            (End::Unit, Node::Lit(Literal::Ident(name), _)) => {
                self.local(name).unwrap_or(Local::Unit)
            }
            (End::Unit, Node::Call { .. } | Node::MethodCall { .. } | Node::Tuple { .. }) => {
                Local::Unit
            }
            (End::Unit, _) => Local::Form(value.span()),
            (_, Node::Closure(closure, _)) => Local::Closure(closure),
            _ => self.type_name(value).map_or(Local::Other, Local::Of),
        };
        self.names.push((name, local));
    }
}
