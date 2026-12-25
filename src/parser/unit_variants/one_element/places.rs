// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The types of expressions and of the places in them, with the names in scope.

use super::types::{Kind, Want};
use super::{Walk, bare};
use crate::ast::{Literal, Node, TypeAnn};

/// The methods of a list, a map or a set that take a value.
const OF_ALL: [&str; 7] = ["push", "insert", "add", "set", "contains", "get", "remove"];

/// Does the statement `node` bind `name`?
fn binds(node: &Node, name: &str) -> bool {
    match node {
        Node::Let { name: own, .. } | Node::Const { name: own, .. } => own == name,
        Node::LetTuple { names, .. } => names.iter().any(|own| own == name),
        _ => false,
    }
}

/// Is the type of `node` that of a name that is `own`, or of a part of one?
fn reads(node: &Node, own: &dyn Fn(&str) -> bool) -> bool {
    match bare(node) {
        Node::Lit(Literal::Ident(name), _) => own(name),
        Node::Call { callee, .. } => own(callee),
        Node::FieldAccess { receiver, .. } | Node::IndexAccess { receiver, .. } => {
            reads(receiver, own)
        }
        Node::ArrayLit { elements, .. } => elements.first().is_some_and(|e| reads(e, own)),
        Node::If { then_branch, .. } => then_branch.last().is_some_and(|n| reads(n, own)),
        Node::Block { stmts, .. } => stmts.last().is_some_and(|n| reads(n, own)),
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => body.last().is_some_and(|n| reads(n, own)),
        _ => false,
    }
}

impl Walk<'_> {
    /// The type of argument `at` of a method call.
    pub(super) fn method_argument(&self, call: &Node, at: usize) -> Want {
        let Node::MethodCall {
            receiver,
            method,
            args,
            ..
        } = call
        else {
            return Want::Unknown;
        };
        let of = self.type_of(receiver);
        let known = self.types.kind(&of) != Kind::Unknown;
        // A list, a map and a set have methods of the language, a record of the file has not.
        let builtin = known && !self.types.is_declared(&of) && OF_ALL.contains(&method.as_str());
        match self.types.method(&of, method, at) {
            _ if !known => return Want::Unknown,
            Some(want) if !builtin => return want,
            None if !builtin => return Want::Unknown,
            _ => {}
        }
        match method.as_str() {
            "push" | "insert" | "add" | "set" if at + 1 == args.len() => self.types.element(&of),
            "push" | "insert" | "add" | "set" | "contains" | "get" | "remove" => {
                self.types.key(&of)
            }
            _ => Want::Unknown,
        }
    }

    pub(super) fn type_of(&self, node: &Node) -> Want {
        match bare(node) {
            Node::Lit(Literal::Ident(name), _) => self.local(name),
            Node::SetLit { .. } => Want::Type(TypeAnn::Named("set".to_string())),
            Node::As { ty, .. } => self.types.written(ty),
            Node::Closure(closure, _) => Want::Type(TypeAnn::FnPtr {
                params: closure.params.iter().map(|p| p.ty.clone()).collect(),
                ret: closure.ret_type.clone().map(Box::new),
            }),
            Node::StructLit { name, .. } => Want::Type(TypeAnn::Named(name.clone())),
            Node::ArrayLit { elements, .. } => {
                let element = match elements.first().map(|e| self.type_of(e)) {
                    Some(Want::Type(ty)) => ty,
                    Some(Want::Value) => TypeAnn::ScalarI64,
                    _ => return Want::Unknown,
                };
                Want::Type(TypeAnn::Slice {
                    mutable: false,
                    element: Box::new(element),
                })
            }
            call @ Node::Call { .. } => self.result(call),
            Node::FieldAccess {
                receiver, field, ..
            } => self.field(receiver, field),
            Node::IndexAccess { receiver, .. } => self.types.element(&self.type_of(receiver)),
            Node::Block { stmts, .. } => self.end_of(stmts),
            Node::If { then_branch, .. } => self.end_of(then_branch),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.end_of(body),
            Node::MethodCall { .. }
            | Node::Match { .. }
            | Node::MapLit { .. }
            | Node::Try { .. } => Want::Unknown,
            _ => Want::Value,
        }
    }

    fn end_of(&self, statements: &[Node]) -> Want {
        let Some((last, before)) = statements.split_last() else {
            return Want::Value;
        };
        let own = |name: &str| before.iter().any(|node| binds(node, name));
        match reads(last, &own) {
            // The name of the block is not in scope here.
            true => Want::Unknown,
            false => self.type_of(last),
        }
    }

    /// The type of the name in scope that `call` calls: it goes before a function of the file.
    fn held_function(&self, call: &Node) -> Option<&TypeAnn> {
        const OTHER: &TypeAnn = &TypeAnn::ScalarI64;
        let Node::Call { callee, .. } = call else {
            return None;
        };
        let (_, want) = self.locals.iter().rev().find(|(name, _)| name == callee)?;
        Some(match want {
            Want::Type(ty) => self.types.resolve(ty),
            _ => OTHER,
        })
    }

    /// The type of argument `at` of `call`, which stands at a place of type `want`.
    pub(super) fn argument(&self, call: &Node, at: usize, want: &Want) -> Want {
        match self.held_function(call) {
            Some(TypeAnn::FnPtr { params, .. }) => {
                params.get(at).cloned().map_or(Want::Unknown, Want::Type)
            }
            Some(_) => Want::Unknown,
            None => self.types.argument(call, at, want),
        }
    }

    fn result(&self, call: &Node) -> Want {
        match self.held_function(call) {
            Some(TypeAnn::FnPtr { ret: Some(ty), .. }) => Want::Type((**ty).clone()),
            Some(_) => Want::Unknown,
            None => self.types.result(call),
        }
    }

    /// The type of `owner.field`. A record of another file can have a field of the same name, so
    /// this file says nothing of a value whose type it does not know.
    pub(super) fn field(&self, owner: &Node, field: &str) -> Want {
        match self.type_of(owner) {
            Want::Type(TypeAnn::Named(name)) => self.types.field(Some(&name), field),
            of if self.types.kind(&of) == Kind::Unknown => Want::Unknown,
            _ => self.types.field(None, field),
        }
    }
}
