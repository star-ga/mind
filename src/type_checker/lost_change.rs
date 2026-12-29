// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `lost_change`: a `&mut` parameter gets a new value. Only the name in the function
//! has it, the caller sees nothing. A store into a field or an element reaches the caller. A
//! function that reads the parameter in a `return` or in its tail gives the value back itself:
//! it is not warned, unless another file can call it. A call whose variable is read afterwards is
//! refused (`calls`).
// Rust today; the MIND replacement is the name pass of the self-hosted front end.
#![cfg(feature = "std-surface")]

mod calls;

use std::collections::{BTreeMap, BTreeSet};

use super::{Pretty, diag_from_span, nerve_walk};
use crate::ast::{FnDefData, Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::{LOST_CHANGE_CODE, Severity};

/// The `&mut` parameters that are seen at one place; `true`: the target is one number or `bool`.
type Lent = BTreeMap<String, bool>;

/// One warning for each parameter of each function, at its first assignment, and a refusal of each
/// call that loses the value.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let mut changed = calls::Changed::new();
    let mut functions: Vec<&FnDefData> = Vec::new();
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            let Node::FnDef(function, _) = node else {
                return;
            };
            let mut walk = Walk::default();
            let gives = function.ret_type.is_some();
            walk.list(&function.body, &lent(function), gives);
            functions.push(function);
            for (name, span) in walk.lost {
                let at = function.params.iter().position(|p| p.name == name);
                let known = changed.entry(function.name.clone()).or_default();
                let sets = |n: &Node| matches!(n, Node::Assign { name: to, .. } if *to == name);
                known.extend(at.map(|at| calls::Lost {
                    at,
                    param: name.clone(),
                    surely: nerve_walk::straight(&function.body).iter().any(sets),
                    given: walk.given.contains(&name),
                }));
                if walk.given.contains(&name) && !function.is_pub {
                    continue;
                }
                let message = format!(
                    "the change of `{name}` does not reach the caller; if the caller needs it, \
                     return it and assign it at the call"
                );
                let mut warning = diag_from_span(src, file, message, span, LOST_CHANGE_CODE);
                warning.severity = Severity::Warning;
                errors.push(warning);
            }
        });
    }
    if !changed.is_empty() {
        for function in functions {
            calls::check(function, &changed, (src, file), errors);
        }
    }
}

fn lent(function: &FnDefData) -> Lent {
    let lent = function.params.iter().filter_map(|param| {
        let number = match &param.ty {
            TypeAnn::Ref {
                mutable: true,
                target,
            } => number(target),
            TypeAnn::Slice { mutable: true, .. } => false,
            _ => return None,
        };
        Some((param.name.clone(), number))
    });
    lent.collect()
}

fn number(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool
        | TypeAnn::ScalarU32 => true,
        TypeAnn::Named(name) => [
            "i8", "i16", "u8", "u16", "u64", "isize", "usize", "f32", "q16",
        ]
        .contains(&name.as_str()),
        _ => false,
    }
}

/// Is `value` surely another value than the record or the list that the parameter holds?
fn new_value(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => new_value(inner),
        Node::Lit(Literal::Int(_) | Literal::Float(_) | Literal::Str(_), _)
        | Node::Binary { .. }
        | Node::StructLit { .. }
        | Node::ArrayLit { .. }
        | Node::MapLit { .. }
        | Node::SetLit { .. }
        | Node::Tuple { .. } => true,
        _ => false,
    }
}

#[derive(Default)]
struct Walk {
    /// The first lost assignment of each parameter, in the order of the source.
    lost: Vec<(String, Span)>,
    /// The parameters that a `return` or the tail reads.
    given: BTreeSet<String>,
}

impl Walk {
    /// The statements of one block: what it declares hides a parameter in it alone. `tail`:
    /// the value of the last one is what the function gives.
    fn list(&mut self, statements: &[Node], around: &Lent, tail: bool) {
        let mut lent = around.clone();
        for (at, statement) in statements.iter().enumerate() {
            self.node(statement, &mut lent, tail && at + 1 == statements.len());
        }
    }

    /// The body of a loop, in which its variable hides a parameter.
    fn each(&mut self, var: &str, body: &[Node], around: &Lent) {
        let mut inner = around.clone();
        inner.remove(var);
        self.list(body, &inner, false);
    }

    /// Each parameter that `value` reads goes back to the caller with it.
    fn give(&mut self, value: &Node, lent: &Lent) {
        nerve_walk::walk(value, &mut |node| {
            if let Node::Lit(Literal::Ident(name), _) = node {
                if lent.contains_key(name) {
                    self.given.insert(name.clone());
                }
            }
        });
    }

    fn node(&mut self, node: &Node, lent: &mut Lent, tail: bool) {
        match node {
            Node::Let { name, value, .. } => {
                self.node(value, lent, false);
                lent.remove(name);
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value, lent, false);
                names.iter().for_each(|name| _ = lent.remove(name));
            }
            Node::Const { name, .. } => _ = lent.remove(name),
            Node::Assign { name, value, span } => {
                self.node(value, lent, false);
                let lost = lent.get(name).is_some_and(|&n| n || new_value(value));
                if lost && self.lost.iter().all(|(told, _)| told != name) {
                    self.lost.push((name.clone(), *span));
                }
            }
            // A function of its own has its own parameters, a closure sees none as `&mut`.
            Node::FnDef(..) | Node::Closure(..) => {}
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    self.give(value, lent);
                    self.node(value, lent, false);
                }
            }
            Node::Block { stmts, .. } => self.list(stmts, lent, tail),
            Node::Region { body, .. } => self.list(body, lent, tail),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, lent, false);
                self.list(then_branch, lent, tail);
                self.list(else_branch.as_deref().unwrap_or_default(), lent, tail);
            }
            Node::While { cond, body, .. } => {
                self.node(cond, lent, false);
                self.list(body, lent, false);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, lent, false);
                self.node(end, lent, false);
                self.each(var, body, lent);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection, lent, false);
                self.each(var, body, lent);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, lent, false);
                for arm in arms {
                    let mut inner = lent.clone();
                    unbind(&arm.pattern, &mut inner);
                    if let Some(guard) = &arm.guard {
                        self.node(guard, &mut inner, false);
                    }
                    self.node(&arm.body, &mut inner, tail);
                }
            }
            _ => {
                if tail {
                    self.give(node, lent);
                }
                nerve_walk::for_each_child(node, &mut |child| self.node(child, lent, false));
            }
        }
    }
}

/// Remove the names that `pattern` binds.
fn unbind(pattern: &Pattern, lent: &mut Lent) {
    match pattern {
        Pattern::Ident(name) => _ = lent.remove(name),
        Pattern::EnumVariant { args: parts, .. } | Pattern::Tuple(parts) => {
            parts.iter().for_each(|p| unbind(p, lent));
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().for_each(|(_, p)| unbind(p, lent)),
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}
