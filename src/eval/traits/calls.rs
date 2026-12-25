// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The call-site check of a trait method (E2708). The type of a receiver is that
//! of the binding the call sees: the innermost one, until its scope ends.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Node, Param, Pattern, TypeAnn};
use crate::diagnostics::Diagnostic;

/// Every name that `pattern` binds.
pub(in crate::eval) fn pattern_names(pattern: &Pattern) -> Vec<&str> {
    match pattern {
        Pattern::Ident(name) => vec![name],
        Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
            args.iter().flat_map(pattern_names).collect()
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().flat_map(|(_, p)| pattern_names(p)).collect()
        }
        Pattern::Literal(_) | Pattern::Wildcard => Vec::new(),
    }
}

/// Receiver name to struct name, only where the struct is locally obvious.
type Types = BTreeMap<String, String>;

pub(super) struct Calls<'a> {
    pub(super) method_to_trait: &'a BTreeMap<String, String>,
    pub(super) impls: &'a BTreeSet<(String, String)>,
    pub(super) existing_fns: &'a BTreeSet<String>,
    /// The declared struct result of each function of the module.
    pub(super) returns: Types,
    pub(super) source: &'a str,
    pub(super) file: Option<&'a str>,
}

impl Calls<'_> {
    pub(super) fn check_fn(&self, params: &[Param], body: &[Node], diags: &mut Vec<Diagnostic>) {
        let mut types = Types::new();
        for p in params {
            if let TypeAnn::Named(t) = &p.ty {
                types.insert(p.name.clone(), t.clone());
            }
        }
        self.scope(body, types, diags);
    }

    /// Statements of a scope of their own: what they bind ends with them.
    fn scope(&self, stmts: &[Node], mut types: Types, diags: &mut Vec<Diagnostic>) {
        for stmt in stmts {
            self.walk(stmt, &mut types, diags);
        }
    }

    fn struct_of(&self, value: &Node, types: &Types) -> Option<String> {
        match value {
            Node::StructLit { name, .. } => Some(name.clone()),
            Node::Lit(Literal::Ident(name), _) => types.get(name).cloned(),
            Node::Call { callee, .. } => self.returns.get(callee).cloned(),
            Node::Paren(inner, _) => self.struct_of(inner, types),
            _ => None,
        }
    }

    fn walk(&self, node: &Node, types: &mut Types, diags: &mut Vec<Diagnostic>) {
        match node {
            Node::Let {
                name, ann, value, ..
            } => {
                self.walk(value, types, diags);
                let found = match ann {
                    Some(TypeAnn::Named(t)) => Some(t.clone()),
                    _ => self.struct_of(value, types),
                };
                bind(name, found, types);
            }
            Node::LetTuple { names, value, .. } => {
                self.walk(value, types, diags);
                for name in names {
                    types.remove(name);
                }
            }
            Node::Block { stmts, .. } => self.scope(stmts, types.clone(), diags),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.walk(cond, types, diags);
                self.scope(then_branch, types.clone(), diags);
                if let Some(branch) = else_branch {
                    self.scope(branch, types.clone(), diags);
                }
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.walk(cond, types, diags);
                self.scope(body, types.clone(), diags);
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.scope(body, types.clone(), diags),
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.walk(start, types, diags);
                self.walk(end, types, diags);
                let mut inner = types.clone();
                inner.remove(var);
                self.scope(body, inner, diags);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.walk(collection, types, diags);
                let mut inner = types.clone();
                inner.remove(var);
                self.scope(body, inner, diags);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.walk(scrutinee, types, diags);
                for arm in arms {
                    let mut inner = types.clone();
                    // A bare name is the scrutinee; a payload is not tracked.
                    if let Pattern::Ident(name) = &arm.pattern {
                        bind(name, self.struct_of(scrutinee, types), &mut inner);
                    } else {
                        for name in pattern_names(&arm.pattern) {
                            inner.remove(name);
                        }
                    }
                    for node in arm.guard.iter().chain([&arm.body]) {
                        self.walk(node, &mut inner, diags);
                    }
                }
            }
            _ => {
                if let Node::MethodCall {
                    receiver,
                    method,
                    span,
                    ..
                } = node
                {
                    self.check_call(receiver, method, *span, types, diags);
                }
                for child in crate::eval::closures::node_children_ref(node) {
                    self.walk(child, types, diags);
                }
            }
        }
    }

    /// Flag a trait-method call on a statically known concrete receiver.
    fn check_call(
        &self,
        receiver: &Node,
        method: &str,
        span: crate::ast::Span,
        types: &Types,
        diags: &mut Vec<Diagnostic>,
    ) {
        let Node::Lit(Literal::Ident(var), _) = receiver else {
            return;
        };
        let (Some(t), Some(trait_name)) = (types.get(var), self.method_to_trait.get(method)) else {
            return;
        };
        let mangled = format!("{}_{}", t.to_lowercase(), method);
        if self.impls.contains(&(t.clone(), method.to_string()))
            || self.existing_fns.contains(&mangled)
        {
            return;
        }
        diags.push(super::err(
            self.source,
            self.file,
            span,
            "E2708",
            format!("no implementation of trait `{trait_name}` (method `{method}`) for type `{t}`"),
            "Add `impl <Trait> for <Type> { fn <method>(self, ...) { .. } }`, \
             or call a defined method. (Lowering would otherwise fail to resolve \
             this method — never silently return 0.)",
        ));
    }
}

fn bind(name: &str, found: Option<String>, types: &mut Types) {
    match found {
        Some(t) => types.insert(name.to_string(), t),
        None => types.remove(name),
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pattern_names_every_binding_once() {
        let names = Pattern::Tuple(vec![Pattern::Ident("a".into()), Pattern::Wildcard]);
        let whole = Pattern::EnumVariant {
            path: "E::V".into(),
            args: vec![names, Pattern::Ident("b".into())],
        };
        assert_eq!(pattern_names(&whole), ["a", "b"]);
    }
}
