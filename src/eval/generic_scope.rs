// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The concrete type of the argument of each call to a generic function, read in the lexical
//! scope of that call. The lowering picks the instance from this table and the gate of the
//! unresolved generic calls (`abi_gate`) refuses what is not in it.
//!
//! One table by bare name for a whole function gave the instance of an outer local: a `u8`
//! parameter typed the `i64` local of the same name in a branch or in a tuple `let`.

use std::cell::RefCell;
use std::collections::HashMap;

use super::generic_instance::result_argument;
use super::infer_concrete_arg_type;
use super::mangle_suffix;
use crate::ast::{Literal, Node, Param, Pattern, Span, TypeAnn};
use crate::eval::closures::node_children_ref;

#[path = "generic_scope_calculated.rs"]
mod calculated;
pub(crate) use calculated::calculated;
#[cfg(feature = "std-surface")]
pub(crate) use calculated::of_bits;
#[path = "generic_records.rs"]
pub(crate) mod records;

/// The type of each generic argument that has one, by the span of the argument.
pub(crate) type ArgTypes = HashMap<Span, TypeAnn>;
/// The scalar type of each local that has one, in one scope.
type Scope = HashMap<String, TypeAnn>;

thread_local! {
    static ACTIVE: RefCell<ArgTypes> = RefCell::default();
    /// The type parameters of the instance that is lowered which no argument gives.
    static LEFT: RefCell<Vec<String>> = RefCell::default();
}

/// Name the type parameters that the next bodies keep as names; none after an instance.
pub(super) fn leave(names: Vec<String>) {
    LEFT.with(|left| left.replace(names));
}

fn is_left(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Named(n) if LEFT.with(|left| left.borrow().contains(n)))
}

/// Restores the table of the enclosing function when the body is lowered.
pub(super) struct Guard(Option<ArgTypes>);

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            ACTIVE.with(|active| active.replace(previous));
        }
    }
}

/// Install the table of one function body. A module without a generic function builds none.
pub(super) fn enter(
    generic: bool,
    params: &[Param],
    body: &[Node],
    fn_returns: &HashMap<String, TypeAnn>,
) -> Guard {
    if !generic {
        return Guard(None);
    }
    let table = arg_types(params, body, fn_returns);
    Guard(Some(ACTIVE.with(|active| active.replace(table))))
}

/// The type of the generic argument `arg`. Outside a function body no local has a type.
pub(super) fn arg_type(arg: &Node, fn_returns: &HashMap<String, TypeAnn>) -> Option<TypeAnn> {
    ACTIVE
        .with(|active| active.borrow().get(&arg.span()).cloned())
        .or_else(|| infer_concrete_arg_type(arg, &Scope::new(), fn_returns))
        .or_else(|| records::record_of(arg, &Scope::new(), fn_returns))
}

/// The argument types of every call in a function body.
pub(crate) fn arg_types(
    params: &[Param],
    body: &[Node],
    fn_returns: &HashMap<String, TypeAnn>,
) -> ArgTypes {
    let mut walk = Walk {
        fn_returns,
        found: ArgTypes::new(),
    };
    let mut scope = Scope::new();
    for p in params {
        bind(&mut scope, &p.name, Some(p.ty.clone()), element_of(&p.ty));
    }
    walk.all(body, &mut scope);
    walk.found
}

struct Walk<'a> {
    fn_returns: &'a HashMap<String, TypeAnn>,
    found: ArgTypes,
}

impl Walk<'_> {
    fn all(&mut self, stmts: &[Node], scope: &mut Scope) {
        for stmt in stmts {
            self.node(stmt, scope);
        }
    }

    /// The statements of an inner scope: what they bind ends with them.
    fn inner(&mut self, stmts: &[Node], scope: &Scope) {
        self.all(stmts, &mut scope.clone());
    }

    fn typed(&self, value: &Node, scope: &Scope) -> Option<TypeAnn> {
        infer_concrete_arg_type(value, scope, self.fn_returns)
            .or_else(|| records::record_of(value, scope, self.fn_returns))
    }

    /// The declared type of a local or a result: a list, a map, a tuple or an `Option`.
    fn whole(&self, value: &Node, scope: &Scope) -> Option<TypeAnn> {
        match value {
            Node::Paren(inner, _) => self.whole(inner, scope),
            Node::Lit(Literal::Ident(name), _) => scope.get(name).cloned(),
            Node::Call { callee, .. } => {
                let ret = self.fn_returns.get(callee)?;
                result_argument(ret).is_none().then(|| ret.clone())
            }
            _ => None,
        }
    }

    /// The types of the arguments of one call, and of the elements of an array literal there.
    fn record(&mut self, args: &[Node], scope: &Scope) {
        for arg in args {
            match arg {
                Node::ArrayLit { elements, .. } => self.record(elements, scope),
                Node::Ref { inner, .. } => self.record(std::slice::from_ref(inner), scope),
                _ => {}
            }
            if let Some(ty) = self.typed(arg, scope).or_else(|| self.whole(arg, scope)) {
                self.found.insert(arg.span(), ty);
            }
        }
    }

    fn node(&mut self, node: &Node, scope: &mut Scope) {
        match node {
            Node::Let {
                name, ann, value, ..
            } => {
                self.node(value, scope);
                // A declared type with no instance is no reason to read the type of the value,
                // but a left type parameter says nothing: its value has its own type.
                let ty = match ann {
                    Some(a) if !is_left(a) => Some(a.clone()),
                    _ => self.typed(value, scope),
                };
                bind(scope, name, ty, ann.as_ref().and_then(element_of));
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value, scope);
                let mut tuple = value.as_ref();
                while let Node::Paren(inner, _) = tuple {
                    tuple = inner;
                }
                let types: Vec<Option<TypeAnn>> = match tuple {
                    Node::Tuple { elements, .. } => {
                        elements.iter().map(|e| self.typed(e, scope)).collect()
                    }
                    _ => Vec::new(),
                };
                for (at, name) in names.iter().enumerate() {
                    bind(scope, name, types.get(at).cloned().flatten(), None);
                }
            }
            Node::Call { args, .. } => {
                self.record(args, scope);
                for arg in args {
                    self.node(arg, scope);
                }
            }
            Node::MethodCall { receiver, args, .. } => {
                self.record(args, scope);
                self.node(receiver, scope);
                for arg in args {
                    self.node(arg, scope);
                }
            }
            Node::Block { stmts, .. } => self.inner(stmts, scope),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.inner(body, scope),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, scope);
                self.inner(then_branch, scope);
                if let Some(other) = else_branch {
                    self.inner(other, scope);
                }
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond, scope);
                self.inner(body, scope);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, scope);
                self.node(end, scope);
                let mut body_scope = scope.clone();
                bind(&mut body_scope, var, self.typed(start, scope), None);
                self.all(body, &mut body_scope);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection, scope);
                let element = match collection.as_ref() {
                    Node::Lit(Literal::Ident(name), _) => scope.get(&element_key(name)).cloned(),
                    Node::ArrayLit { elements, .. } => {
                        elements.first().and_then(|e| self.typed(e, scope))
                    }
                    _ => None,
                };
                let mut body_scope = scope.clone();
                bind(&mut body_scope, var, element, None);
                self.all(body, &mut body_scope);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, scope);
                for arm in arms {
                    let mut arm_scope = scope.clone();
                    shadow(&arm.pattern, &mut arm_scope);
                    if let Some(guard) = &arm.guard {
                        self.node(guard, &mut arm_scope);
                    }
                    self.node(&arm.body, &mut arm_scope);
                }
            }
            other => {
                for child in node_children_ref(other) {
                    self.node(child, scope);
                }
            }
        }
    }
}

/// The key of the element type of a declared array: no identifier holds a `[`.
fn element_key(name: &str) -> String {
    format!("[{name}]")
}

/// The scalar element type of a declared array or slice.
fn element_of(ty: &TypeAnn) -> Option<TypeAnn> {
    let element = match ty {
        TypeAnn::Generic { name, args } if name == "array" => args.first()?,
        TypeAnn::Slice { element, .. } => element,
        TypeAnn::Ref { target, .. } => return element_of(target),
        _ => return None,
    };
    mangle_suffix(element).is_some().then(|| element.clone())
}

/// A new local `name`: what is not known about it is not read from an outer one.
fn bind(scope: &mut Scope, name: &str, ty: Option<TypeAnn>, element: Option<TypeAnn>) {
    for (key, value) in [(name.to_string(), ty), (element_key(name), element)] {
        match value {
            Some(value) => scope.insert(key, value),
            None => scope.remove(&key),
        };
    }
}

/// A name that a pattern binds hides the outer local; its type is not known here.
fn shadow(pattern: &Pattern, scope: &mut Scope) {
    match pattern {
        Pattern::Ident(name) => bind(scope, name, None, None),
        Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
            args.iter().for_each(|p| shadow(p, scope));
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().for_each(|(_, p)| shadow(p, scope));
        }
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}
