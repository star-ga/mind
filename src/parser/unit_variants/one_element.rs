// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `{ a }`: one expression in braces, without a comma.
//!
//! The grammar reads a block (`BlockExpression`), and it gives `a`. Where the program writes
//! the type of the place and it is `set<T>`, the braces are a set of one element, as in 0.10.
//! Where the file does not tell the type of the place, they are refused. They were a set at
//! each place, and `let n: i64 = { 5 };` bound the address of it.
//!
//! The step runs after the parse: `fmt`, `doc` and `lint` keep the text as it is written.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

mod constants;
mod names;
mod places;
mod types;
mod uses;

use std::collections::BTreeSet;

use super::Refusal;
use crate::ast::{BinOp, Literal, Module, Node, Pattern, TypeAnn};
use crate::eval::closures::node_children_mut;
use constants::has_constant;
use names::ends;
use types::{Kind, Types, Want};

const REFUSED: &str = "braces with one expression where the type of the place is not known: \
                       a set of one element is `{ a, }`, the value itself is `a`";

/// Make each `{ a }` of `module` that is no set a block. `ones` are their starts.
pub(super) fn decide(module: &mut Module, ones: &BTreeSet<usize>, out: &mut Vec<Refusal>) {
    if ones.is_empty() {
        return;
    }
    let types = Types::of(module);
    let mut walk = Walk {
        types: &types,
        ones,
        locals: Vec::new(),
        result: Want::Value,
        at_file: true,
        file: match module.items.iter().any(has_constant) {
            true => module.items.clone(),
            false => Vec::new(),
        },
        out,
    };
    walk.list(&mut module.items, &Want::Value);
}

struct Walk<'t> {
    types: &'t Types,
    ones: &'t BTreeSet<usize>,
    /// The names in scope with their types, innermost last.
    locals: Vec<(String, Want)>,
    /// The result of the function around the cursor.
    result: Want,
    /// The cursor stands in no function.
    at_file: bool,
    /// The items as they were, for the uses of a constant without a type.
    file: Vec<Node>,
    out: &'t mut Vec<Refusal>,
}

/// The node below parentheses and `&`.
fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) | Node::Ref { inner, .. } => bare(inner),
        other => other,
    }
}

fn without_parens(mut node: &mut Node) -> &mut Node {
    while let Node::Paren(inner, _) = node {
        node = inner;
    }
    node
}

/// A list, a map or a set.
fn is_literal(node: &Node) -> bool {
    matches!(
        bare(node),
        Node::ArrayLit { .. } | Node::MapLit { .. } | Node::SetLit { .. }
    )
}

impl Walk<'_> {
    /// Is `node` a `{ a }` without a comma?
    fn is_one(&self, node: &Node) -> bool {
        matches!(bare(node), Node::SetLit { elements, span }
            if elements.len() == 1 && self.ones.contains(&span.start()))
    }

    /// Is the value a number, as in `5`, `{ -5 }` or `n + 1`?
    fn is_number(&self, node: &Node) -> bool {
        match bare(node) {
            Node::Lit(Literal::Int(_), _) => true,
            Node::Lit(Literal::Ident(name), _) => {
                matches!(
                    self.local(name),
                    Want::Type(TypeAnn::ScalarI32 | TypeAnn::ScalarI64)
                )
            }
            Node::SetLit { elements, .. } => elements.iter().all(|e| self.is_number(e)),
            Node::Neg { operand, .. } => self.is_number(operand),
            form if !ends(form).is_empty() => ends(form).iter().all(|end| self.is_number(end)),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                ..
            } => self.is_number(left),
            _ => false,
        }
    }

    fn local(&self, name: &str) -> Want {
        let found = self.locals.iter().rev().find(|(n, _)| n == name);
        found.map_or(Want::Unknown, |(_, want)| want.clone())
    }

    /// Statements in order. `want` is for the last one.
    fn list(&mut self, nodes: &mut [Node], want: &Want) {
        let scope = self.locals.len();
        for i in 0..nodes.len() {
            let last = i + 1 == nodes.len();
            let (head, rest) = nodes.split_at_mut(i + 1);
            let constant = self.at_file && matches!(head[i], Node::Const { .. });
            match &mut head[i] {
                Node::Let {
                    name, ann, value, ..
                }
                | Node::Const {
                    name,
                    ty: ann,
                    value,
                    ..
                } => {
                    let own = match ann {
                        Some(ann) => {
                            let place = self.types.written(ann);
                            self.node(value, &place);
                            place
                        }
                        None if constant => self.constant(name, value),
                        None => self.bound(name, value, rest, want),
                    };
                    self.locals.push((name.clone(), own));
                }
                Node::LetTuple { names, value, .. } => {
                    let types: Vec<Want> = match without_parens(value) {
                        Node::Tuple { elements, .. } if elements.len() == names.len() => {
                            let parts = names.iter().zip(elements);
                            parts
                                .map(|(name, part)| self.bound(name, part, rest, want))
                                .collect()
                        }
                        value => {
                            self.node(value, &Want::Value);
                            vec![Want::Unknown; names.len()]
                        }
                    };
                    self.locals.extend(names.iter().cloned().zip(types));
                }
                node if last => self.node(node, want),
                node => self.node(node, &Want::Value),
            }
        }
        self.locals.truncate(scope);
    }

    fn bind(&mut self, pattern: &Pattern) {
        match pattern {
            Pattern::Ident(name) => self.locals.push((name.clone(), Want::Unknown)),
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|p| self.bind(p));
            }
            Pattern::EnumStruct { fields, .. } => fields.iter().for_each(|(_, p)| self.bind(p)),
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    /// A function or a closure: its parameters are in scope, and `return` gives its result.
    fn body(&mut self, params: Vec<(String, Want)>, result: Want, body: &mut [Node]) {
        let scope = self.locals.len();
        self.locals.extend(params);
        let outer = std::mem::replace(&mut self.result, result.clone());
        let at_file = std::mem::replace(&mut self.at_file, false);
        self.list(body, &result);
        self.at_file = at_file;
        self.result = outer;
        self.locals.truncate(scope);
    }

    /// `{ a }` at a place of type `want`.
    fn one(&mut self, node: &mut Node, want: &Want) {
        let Node::SetLit { elements, span } = node else {
            return;
        };
        match self.types.kind(want) {
            Kind::Set => self.node(&mut elements[0], &self.types.element(want)),
            // Braces around statements were never a set.
            Kind::Unknown if !matches!(elements[0], Node::Block { .. }) => {
                self.out.push((*span, "E1001", REFUSED.to_string()));
            }
            Kind::Block | Kind::Unknown => {
                let mut inner = match elements.remove(0) {
                    // The statement of this name.
                    Node::Call { callee, args, span } if callee == "print" => {
                        Node::Print { args, span }
                    }
                    other => other,
                };
                let span = *span;
                self.node(&mut inner, want);
                *node = Node::Block {
                    stmts: vec![inner],
                    span,
                };
            }
        }
    }

    /// The receiver of a method or the collection of a `for`: a set can stand there.
    fn head(&mut self, node: &mut Node) {
        let one = self.is_one(node);
        self.node(node, if one { &Want::Unknown } else { &Want::Value });
    }

    fn node(&mut self, node: &mut Node, want: &Want) {
        if matches!(node, Node::SetLit { .. }) && self.is_one(node) {
            return self.one(node, want);
        }
        let value = Want::Value;
        // Read before the parts change.
        let arguments: Vec<Want> = match &*node {
            Node::Call { args, .. } => (0..args.len())
                .map(|i| self.argument(node, i, want))
                .collect(),
            Node::MethodCall { args, .. } => (0..args.len())
                .map(|i| self.method_argument(node, i))
                .collect(),
            _ => Vec::new(),
        };
        match node {
            Node::FnDef(f, _) => {
                let (params, result) = self.types.head(&f.type_params, &f.params, &f.ret_type);
                self.body(params, result, &mut f.body);
            }
            Node::Closure(c, _) => {
                let (params, result) = self.types.head(&[], &c.params, &c.ret_type);
                self.body(params, result, &mut c.body);
            }
            Node::ImplBlock { methods, .. } => self.list(methods, &value),
            Node::Block { stmts, .. } => self.list(stmts, want),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.list(body, want),
            Node::Paren(inner, _) | Node::Ref { inner, .. } => self.node(inner, want),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, &value);
                self.list(then_branch, want);
                if let Some(other) = else_branch {
                    self.list(other, want);
                }
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, &value);
                for arm in arms {
                    let scope = self.locals.len();
                    self.bind(&arm.pattern);
                    if let Some(guard) = &mut arm.guard {
                        self.node(guard, &value);
                    }
                    self.node(&mut arm.body, want);
                    self.locals.truncate(scope);
                }
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond, &value);
                self.list(body, &value);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, &value);
                self.node(end, &value);
                self.locals.push((var.clone(), Want::Value));
                self.list(body, &value);
                self.locals.pop();
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.head(collection);
                let element = self.types.element(&self.type_of(collection));
                self.locals.push((var.clone(), element));
                self.list(body, &value);
                self.locals.pop();
            }
            Node::Return {
                value: Some(given), ..
            } => self.node(given, &self.result.clone()),
            Node::Assign { name, value, .. } => self.node(value, &self.local(name)),
            Node::FieldAssign {
                receiver,
                field,
                value: given,
                ..
            } => {
                let place = self.field(receiver, field);
                self.node(receiver, &value);
                self.node(given, &place);
            }
            Node::IndexAssign {
                receiver,
                index,
                value: given,
                ..
            } => {
                let place = self.types.element(&self.type_of(receiver));
                self.node(receiver, &value);
                self.node(index, &value);
                self.node(given, &place);
            }
            Node::Call { args, .. } => {
                let args = args.iter_mut().zip(&arguments);
                args.for_each(|(arg, want)| self.node(arg, want));
            }
            Node::MethodCall { receiver, args, .. } => {
                self.head(receiver);
                let args = args.iter_mut().zip(&arguments);
                args.for_each(|(arg, want)| self.node(arg, want));
            }
            Node::StructLit { name, fields, .. } => {
                for field in fields {
                    let place = self.types.field(Some(name), &field.name);
                    self.node(&mut field.value, &place);
                }
            }
            Node::As { expr, ty, .. } => {
                let place = self.types.written(ty);
                self.node(expr, &place);
            }
            Node::Tuple { elements, .. } => {
                for (i, element) in elements.iter_mut().enumerate() {
                    self.node(element, &self.types.part(want, i));
                }
            }
            Node::ArrayLit { elements, .. } | Node::SetLit { elements, .. } => {
                let place = self.types.inside(want);
                elements.iter_mut().for_each(|e| self.node(e, &place));
            }
            Node::MapLit { entries, .. } => {
                let (at, place) = (self.types.key(want), self.types.inside(want));
                for (key, given) in entries {
                    self.node(key, &at);
                    self.node(given, &place);
                }
            }
            Node::Binary {
                op: BinOp::Eq | BinOp::Ne,
                left,
                right,
                ..
            } => {
                // `s == { 5 }` with a set `s`.
                let set =
                    |n: &Node| !self.is_one(n) && self.types.kind(&self.type_of(n)) == Kind::Set;
                let set = set(left) || set(right);
                let place = if set { Want::Unknown } else { Want::Value };
                self.node(left, &place);
                self.node(right, &place);
            }
            _ => {
                let children = node_children_mut(node);
                children.into_iter().for_each(|c| self.node(c, &value));
            }
        }
    }
}
