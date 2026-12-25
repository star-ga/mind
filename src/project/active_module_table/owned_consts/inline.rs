// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call in the value of a constant, written out in the module of the constant.
//!
//! The value is lowered where the constant is read, so a call left in it binds the functions of
//! the reader. A function of the constant's module that is one expression over `i64`, after
//! `let` bindings or none, is written in the place of its call. `abs`, `min` and `max` of
//! literals are computed where the module has no function of that name and no other one of the
//! project shows one. Any other call stays, and the reader that would bind it to another function is refused.
//!
//! The integer pass types a value by the two sides of each operation, and it types the values of
//! constants too (`Table::type_project_consts`). A constant keeps its declared type in the
//! written text, so only what stood for an `i64` is converted: an argument, a result and a
//! binding that is written `i64`.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{FnDefData, Literal, Module, Node, Span, TypeAnn};
use crate::eval::int_types::is_float;
use crate::type_checker::nerve_walk;

/// The longest chain of calls that is written out.
const DEPTH: usize = 8;

/// The largest value, in nodes, that is written out: an argument is copied to each use of its
/// parameter, so a chain of calls can grow as a power of its length.
const NODES: usize = 4096;

/// The arguments and `let` bindings of a function body, each with its size in nodes.
type Args<'p> = BTreeMap<&'p str, (Node, usize)>;

struct Owner<'a> {
    module: &'a Module,
    fns: BTreeMap<&'a str, &'a FnDefData>,
    consts: BTreeMap<&'a str, &'a Node>,
    /// The constants that are declared `i64`.
    wide: BTreeSet<&'a str>,
    /// The constants that are a floating point number.
    floats: BTreeSet<&'a str>,
    /// Has the module a function of this name, or does another one of the project show one?
    taken: &'a dyn Fn(&str) -> bool,
}

impl<'a> Owner<'a> {
    fn of(module: &'a Module, taken: &'a dyn Fn(&str) -> bool) -> Self {
        let mut owner = Self {
            module,
            fns: BTreeMap::new(),
            consts: BTreeMap::new(),
            wide: BTreeSet::new(),
            floats: BTreeSet::new(),
            taken,
        };
        owner.add(&module.items);
        owner
    }

    fn add(&mut self, items: &'a [Node]) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => drop(self.fns.insert(&fd.name, fd)),
                Node::Const {
                    name, ty, value, ..
                } => {
                    self.consts.insert(name, value);
                    if *ty == Some(TypeAnn::ScalarI64) {
                        self.wide.insert(name);
                    }
                    let float = matches!(**value, Node::Lit(Literal::Float(_), _));
                    if float || ty.as_ref().is_some_and(is_float) {
                        self.floats.insert(name);
                    }
                }
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }

    fn qualified(&self, span: Span) -> bool {
        let written = &self.module.spelling.call_qualifiers;
        written.iter().any(|(at, _)| *at == span)
    }

    /// The integer that an expanded `node` is written as: a literal, or an `i64` constant of one.
    fn literal(&self, node: &Node, depth: usize) -> Option<i64> {
        match node {
            Node::Lit(Literal::Int(n), _) => (*n >= 0).then_some(*n),
            Node::Lit(Literal::Ident(name), span)
                if depth > 0 && self.wide.contains(name.as_str()) && !self.qualified(*span) =>
            {
                self.literal(self.consts.get(name.as_str())?, depth - 1)
            }
            Node::Paren(inner, _)
            | Node::As {
                expr: inner,
                ty: TypeAnn::ScalarI64,
                ..
            } => self.literal(inner, depth),
            Node::Neg { operand, .. } => self.literal(operand, depth)?.checked_neg(),
            _ => None,
        }
    }

    /// `node` without a call, and its size. `params` holds the arguments inside a function body, and is
    /// `None` in the value of the constant itself.
    fn expand(&self, node: &Node, params: Option<&Args>, depth: usize) -> Option<(Node, usize)> {
        let part = |child: &Node| {
            let found = self.expand(child, params, depth);
            found.map(|(node, size)| (Box::new(node), size))
        };
        let fit = |size: usize| (size <= NODES).then_some(size);
        match node {
            Node::Lit(Literal::Int(_), _) => Some((node.clone(), 1)),
            Node::Lit(Literal::Ident(name), span) => match params {
                None => Some((node.clone(), 1)),
                Some(_) if self.qualified(*span) => None,
                Some(params) => params.get(name.as_str()).cloned().or_else(|| {
                    let name = name.as_str();
                    let own = self.consts.contains_key(name) && !self.floats.contains(name);
                    own.then(|| (node.clone(), 1))
                }),
            },
            Node::Binary {
                op,
                left,
                right,
                span,
            } => {
                let ((left, l), (right, r)) = (part(left)?, part(right)?);
                let size = fit(l + r + 1)?;
                let (op, span) = (*op, *span);
                Some((
                    Node::Binary {
                        op,
                        left,
                        right,
                        span,
                    },
                    size,
                ))
            }
            Node::Paren(inner, span) => {
                let (inner, size) = part(inner)?;
                Some((Node::Paren(inner, *span), fit(size + 1)?))
            }
            Node::Neg { operand, span } => {
                let (operand, size) = part(operand)?;
                let span = *span;
                Some((Node::Neg { operand, span }, fit(size + 1)?))
            }
            Node::Call { callee, args, span } if depth > 0 && !self.qualified(*span) => {
                let Some(fd) = self.fns.get(callee.as_str()) else {
                    let mut values = Vec::new();
                    for arg in args {
                        let (value, _) = self.expand(arg, params, depth)?;
                        values.push(self.literal(&value, depth)?);
                    }
                    let result = builtin(callee, &values)?;
                    if (self.taken)(callee) {
                        return None;
                    }
                    return Some((as_i64(number(result, *span)?, *span), 1));
                };
                let plain = fd.type_params.is_empty()
                    && fd.params.len() == args.len()
                    && fd.params.iter().all(|p| p.ty == TypeAnn::ScalarI64)
                    && fd.ret_type == Some(TypeAnn::ScalarI64);
                let (last, lets) = fd.body.split_last()?;
                if !plain {
                    return None;
                }
                let body = match last {
                    Node::Return { value: Some(v), .. } => v.as_ref(),
                    other => other,
                };
                let mut inner = Args::new();
                for (param, arg) in fd.params.iter().zip(args) {
                    let (value, size) = self.expand(arg, params, depth)?;
                    let used = fd.body.iter().any(|stmt| mentions(stmt, &param.name));
                    // An argument that is computed can stop the program: it must not be lost.
                    if !used && !matches!(value, Node::Lit(Literal::Int(_), _)) {
                        return None;
                    }
                    inner.insert(param.name.as_str(), (as_i64(value, *span), size));
                }
                for (at, stmt) in lets.iter().enumerate() {
                    let Node::Let {
                        name, ann, value, ..
                    } = stmt
                    else {
                        return None;
                    };
                    let typed = matches!(ann, None | Some(TypeAnn::ScalarI64));
                    if !typed || inner.contains_key(name.as_str()) {
                        return None;
                    }
                    let (value, size) = self.expand(value, Some(&inner), depth - 1)?;
                    // As for an argument: a value that is computed must not be lost.
                    let used = fd.body[at + 1..].iter().any(|later| mentions(later, name));
                    if !used && !matches!(value, Node::Lit(Literal::Int(_), _)) {
                        return None;
                    }
                    // Without a written type the binding has the type of its value, and literals
                    // alone have none yet: a later use may give them one.
                    let value = match ann {
                        Some(_) => as_i64(value, *span),
                        None if literals_only(&value) => return None,
                        None => value,
                    };
                    inner.insert(name.as_str(), (value, size));
                }
                let (body, size) = self.expand(body, Some(&inner), depth - 1)?;
                Some((as_i64(body, *span), size))
            }
            _ => None,
        }
    }
}

/// `value` with the conversion that a call makes to an `i64` parameter or result. A literal too:
/// it would else take the type of the operand beside it.
fn as_i64(value: Node, span: Span) -> Node {
    match value {
        Node::As {
            ty: TypeAnn::ScalarI64,
            ..
        } => value,
        _ => Node::As {
            expr: Box::new(value),
            ty: TypeAnn::ScalarI64,
            span,
        },
    }
}

/// Is `node` made of literals only, with no name and no conversion that gives it a type?
fn literals_only(node: &Node) -> bool {
    !nerve_walk::any(node, &|n: &Node| {
        matches!(n, Node::Lit(Literal::Ident(_), _) | Node::As { .. })
    })
}

/// The number `n`: one below 0 is written with its sign, as a negative word means a number above
/// `i64::MAX`.
fn number(n: i64, span: Span) -> Option<Node> {
    let word = |n| Node::Lit(Literal::Int(n), span);
    if n >= 0 {
        return Some(word(n));
    }
    let operand = Box::new(word(n.checked_neg()?));
    Some(Node::Neg { operand, span })
}

/// Is `name` read in `node`?
fn mentions(node: &Node, name: &str) -> bool {
    nerve_walk::any(
        node,
        &|n: &Node| matches!(n, Node::Lit(Literal::Ident(read), _) if read == name),
    )
}

/// The language's own function `name`, of literals.
fn builtin(name: &str, args: &[i64]) -> Option<i64> {
    match (name, args) {
        ("abs", [a]) => a.checked_abs(),
        ("min", [a, b]) => Some(*a.min(b)),
        ("max", [a, b]) => Some(*a.max(b)),
        _ => None,
    }
}

pub(super) fn calls(node: &Node) -> bool {
    nerve_walk::any(node, &|n: &Node| matches!(n, Node::Call { .. }))
}

/// Is one of the functions that `builtin` computes called in `node`?
pub(super) fn calls_built_in(node: &Node) -> bool {
    let named = |callee: &str| matches!(callee, "abs" | "min" | "max");
    nerve_walk::any(
        node,
        &|n: &Node| matches!(n, Node::Call { callee, .. } if named(callee)),
    )
}

/// The value of a constant of `module` with its calls written out; `None` when it has no call
/// or one that cannot be written out. A value that is written out binds no function of its reader.
pub(crate) fn value(module: &Module, value: &Node, taken: &dyn Fn(&str) -> bool) -> Option<Node> {
    if !calls(value) {
        return None;
    }
    let written = Owner::of(module, taken).expand(value, None, DEPTH);
    written.map(|(node, _)| node)
}
