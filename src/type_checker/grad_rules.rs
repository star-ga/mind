// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A `grad(...)` whose path from the loss to a wanted name goes through an
//! operation without a gradient is refused at that operation.
//!
//! The rules are those of the evaluator (`eval::autodiff::rules`). Here stands
//! only what a tensor name is bound to: its type, and the expression that
//! gave its value as long as every name in it still has the binding of then.
//! A name that is not known is never a reason to refuse.
//
// Rust today; the MIND replacement is the autodiff pass of the self-hosted compiler.

use std::collections::{BTreeSet, HashMap};

use super::nerve_walk::{any, for_each_child, walk};
use super::{TypeEnv, diag_from_span, infer_expr, valuetype_from_ann};
use crate::ast::{Literal, Module, Node, Pattern, TypeAnn};
use crate::diagnostics::{Diagnostic, Severity};
use crate::eval::TensorVal;
use crate::eval::autodiff::rules::UNSUPPORTED_OPERATION_CODE;
use crate::eval::autodiff::{TensorEnvEntry, build_graph_loss};
use crate::types::{TensorType, ValueType};

/// Report each such `grad(...)`. Gradients are taken of a program that has no
/// other error, so this check comes last.
pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    if errs.iter().all(|d| d.severity != Severity::Error) {
        errs.extend(found(module, src, file));
    }
}

/// The refusal for a route that runs the source without the whole type check.
pub(crate) fn refuse(module: &Module, src: &str, file: Option<&str>) -> Result<(), String> {
    match found(module, src, file).first() {
        Some(report) => Err(crate::diagnostics::render(src, report)),
        None => Ok(()),
    }
}

fn found(module: &Module, src: &str, file: Option<&str>) -> Vec<Diagnostic> {
    let mut out = Vec::new();
    let is_grad = |node: &Node| matches!(node, Node::CallGrad { .. });
    if module.items.iter().any(|item| any(item, &is_grad)) {
        let mut pass = Pass {
            src,
            file,
            out: &mut out,
        };
        pass.sequence(&module.items, &mut Tensors::default());
    }
    out
}

/// The tensor names of a scope.
#[derive(Clone, Default)]
struct Tensors(HashMap<String, TensorEnvEntry>);

impl Tensors {
    fn read_by(&self, node: &Node) -> bool {
        any(
            node,
            &|n: &Node| matches!(n, Node::Lit(Literal::Ident(name), _) if self.0.contains_key(name)),
        )
    }

    /// `name` has a new value: no expression that reads it can be followed.
    fn changed(&mut self, name: &str) {
        let reads = |n: &Node| matches!(n, Node::Lit(Literal::Ident(read), _) if read == name);
        for entry in self.0.values_mut() {
            if entry.expr.as_ref().is_some_and(|expr| any(expr, &reads)) {
                entry.expr = None;
            }
        }
    }

    fn remove(&mut self, name: &str) {
        self.changed(name);
        self.0.remove(name);
    }

    fn insert(&mut self, name: &str, ty: Option<ValueType>, expr: Option<&Node>) {
        self.remove(name);
        if let Some(ValueType::Tensor(TensorType { dtype, shape })) = ty {
            let entry = TensorEnvEntry {
                value: TensorVal::new(dtype, shape, Some(1.0)),
                expr: expr.cloned(),
                born: 0,
            };
            self.0.insert(name.to_string(), entry);
            // `let x = f(x)`: the name in the expression is the older one.
            self.changed(name);
        }
    }

    fn bind(&mut self, name: &str, ann: Option<&TypeAnn>, value: &Node) {
        let types: TypeEnv = self
            .0
            .iter()
            .map(|(name, entry)| {
                let ty = TensorType::new(entry.value.dtype.clone(), entry.value.shape.clone());
                (name.clone(), ValueType::Tensor(ty))
            })
            .collect();
        let ty = match ann {
            Some(ann) => valuetype_from_ann(ann),
            None => infer_expr(value, &types).ok().map(|(ty, _)| ty),
        };
        let expr = self.read_by(value).then_some(value);
        self.insert(name, ty, expr);
    }

    /// What a branch or a loop assigns has no expression to follow.
    fn forget_assigned(&mut self, node: &Node) {
        walk(node, &mut |n: &Node| {
            if let Node::Assign { name, .. } = n {
                self.changed(name);
                if let Some(entry) = self.0.get_mut(name) {
                    entry.expr = None;
                }
            }
        });
    }
}

struct Pass<'a> {
    src: &'a str,
    file: Option<&'a str>,
    out: &'a mut Vec<Diagnostic>,
}

impl Pass<'_> {
    fn sequence<'n>(&mut self, nodes: impl IntoIterator<Item = &'n Node>, names: &mut Tensors) {
        nodes.into_iter().for_each(|node| self.node(node, names));
    }

    /// A scope of its own: what it binds ends with it.
    fn scope(&mut self, hidden: &[&str], nodes: &[Node], names: &Tensors) {
        let mut inner = names.clone();
        hidden.iter().for_each(|name| inner.remove(name));
        self.sequence(nodes, &mut inner);
    }

    fn node(&mut self, node: &Node, names: &mut Tensors) {
        match node {
            Node::Let {
                name, ann, value, ..
            }
            | Node::Const {
                name,
                ty: ann,
                value,
                ..
            } => {
                self.node(value, names);
                names.bind(name, ann.as_ref(), value);
            }
            Node::Assign { name, value, .. } => {
                self.node(value, names);
                names.bind(name, None, value);
            }
            Node::LetTuple {
                names: bound,
                value,
                ..
            } => {
                self.node(value, names);
                bound.iter().for_each(|name| names.remove(name));
            }
            Node::FnDef(fd, _) => self.function(&fd.params, &fd.body, names),
            Node::Closure(cd, _) => self.function(&cd.params, &cd.body, names),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, names);
                names.forget_assigned(node);
                self.scope(&[], then_branch, names);
                self.scope(&[], else_branch.as_deref().unwrap_or_default(), names);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, names);
                names.forget_assigned(node);
                for arm in arms {
                    let mut inner = names.clone();
                    hide_bound(&arm.pattern, &mut inner);
                    self.sequence(&arm.guard, &mut inner);
                    self.node(&arm.body, &mut inner);
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, names);
                self.node(end, names);
                names.forget_assigned(node);
                self.scope(&[var], body, names);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection, names);
                names.forget_assigned(node);
                self.scope(&[var], body, names);
            }
            Node::Block { stmts, .. } => {
                names.forget_assigned(node);
                self.scope(&[], stmts, names);
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                names.forget_assigned(node);
                self.node(cond, names);
                self.scope(&[], body, names);
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => {
                names.forget_assigned(node);
                self.scope(&[], body, names);
            }
            other => {
                if let Node::CallGrad { loss, wrt, .. } = other {
                    self.gradient(loss, wrt, names);
                }
                for_each_child(other, &mut |child| self.node(child, names));
            }
        }
    }

    fn function(&mut self, params: &[crate::ast::Param], body: &[Node], names: &Tensors) {
        let mut inner = names.clone();
        for param in params {
            inner.insert(&param.name, valuetype_from_ann(&param.ty), None);
        }
        self.sequence(body, &mut inner);
    }

    /// The evaluator says why a loss has no graph; that is no matter of a rule.
    fn gradient(&mut self, loss: &Node, wrt: &[String], names: &Tensors) {
        let Ok((loss, tape, vars)) = build_graph_loss(loss, &names.0, &mut BTreeSet::new()) else {
            return;
        };
        let wanted = vars.into_iter().filter(|(name, _)| wrt.contains(name));
        if let Some(operation) = tape.operation_without_a_rule(loss, &wanted.collect()) {
            self.out.push(diag_from_span(
                self.src,
                self.file,
                operation.message(),
                operation.place(self.src),
                UNSUPPORTED_OPERATION_CODE,
            ));
        }
    }
}

fn hide_bound(pattern: &Pattern, names: &mut Tensors) {
    match pattern {
        Pattern::Ident(name) => names.remove(name),
        Pattern::EnumVariant { args, .. } | Pattern::Tuple(args) => {
            args.iter().for_each(|p| hide_bound(p, names));
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().for_each(|(_, p)| hide_bound(p, names));
        }
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}
