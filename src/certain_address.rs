// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where an address surely leaves a program as a number: a text, record, tuple or list literal
//! that comes, directly or through plain `let`s, to a `print` or to the result of `main` on its
//! straight line. Only there is the address refused; anywhere else it is a warning. Without a
//! `main` the top-level statements are the line.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{BinOp, Literal, Module, Node, TypeAnn};
use crate::eval::string_equality::{Refused, RefusedKind};
use crate::type_checker::nerve_walk;

/// The names of an address in the two refusals of the build: a `print` of it and the exit status.
pub(crate) const PRINTED: &str = "the address of a struct or a text";
pub(crate) const EXIT: &str = "the exit status, and this is the address of a record";

/// A refusal of the build for an address that does not surely leave is a warning.
pub(crate) fn soften(module: &Module, refused: &mut [Refused]) {
    let address = |r: &Refused| {
        r.kind == RefusedKind::PrintAggregate(PRINTED)
            || (r.kind == RefusedKind::Place(false) && r.what == EXIT)
    };
    if refused.iter().any(address) {
        let certain = certain(module);
        for r in refused.iter_mut() {
            if address(r) && !certain.contains(&r.span.start()) {
                r.kind = RefusedKind::AddressLeaves;
            }
        }
    }
}

/// What a value is, by the text of the line alone.
#[derive(Clone)]
enum Known {
    /// The address of a literal, and the places that it came through.
    Address(Vec<usize>),
    /// A number that the source writes; `true` when it is surely odd. A product by an even number
    /// can lose the address, as in the eight bits of an exit status.
    Number(bool),
    Unknown,
}

struct Line<'a> {
    names: BTreeMap<&'a str, Known>,
    found: BTreeSet<usize>,
}

/// The start offsets of the values on the way of an address that surely leaves.
pub(crate) fn certain(module: &Module) -> BTreeSet<usize> {
    let mut line = Line {
        names: BTreeMap::new(),
        found: BTreeSet::new(),
    };
    let main = module.items.iter().find_map(|item| match item {
        Node::FnDef(fd, _) if fd.name == "main" => Some(&fd.body),
        _ => None,
    });
    line.run(main.map_or(&module.items[..], |body| &body[..]));
    line.found
}

impl<'a> Line<'a> {
    fn run(&mut self, stmts: &'a [Node]) {
        for (at, stmt) in stmts.iter().enumerate() {
            if matches!(stmt, Node::FnDef(..) | Node::ImplBlock { .. }) {
                continue;
            }
            // Behind what can not be followed, nothing is certain.
            if nerve_walk::any(stmt, &stops) {
                return;
            }
            match stmt {
                Node::Let { name, value, .. } => {
                    let known = self.value(value);
                    self.names.insert(name, known);
                }
                Node::Assign { name, .. } => {
                    self.names.remove(name.as_str());
                }
                // A store through any receiver can change the record behind every such name.
                Node::FieldAssign { .. } | Node::IndexAssign { .. } => {
                    self.names
                        .retain(|_, known| !matches!(known, Known::Address(_)));
                }
                Node::LetTuple { names, .. } => {
                    for name in names {
                        self.names.remove(name.as_str());
                    }
                }
                Node::Print { args, .. } => args.iter().for_each(|arg| self.leaves(arg)),
                Node::Return { value, .. } => {
                    if let Some(value) = value {
                        self.leaves(value);
                    }
                    return;
                }
                last if at + 1 == stmts.len() => self.leaves(last),
                _ => {}
            }
        }
    }

    fn leaves(&mut self, node: &Node) {
        if let Known::Address(places) = self.value(node) {
            self.found.extend(places);
        }
    }

    fn value(&self, node: &Node) -> Known {
        let mut known = match node {
            Node::Lit(Literal::Str(_), _)
            | Node::StructLit { .. }
            | Node::Tuple { .. }
            | Node::ArrayLit { .. }
            | Node::MapLit { .. }
            | Node::SetLit { .. } => Known::Address(Vec::new()),
            Node::Lit(Literal::Int(n), _) => Known::Number(*n % 2 != 0),
            Node::Lit(Literal::Ident(name), _) => {
                let known = self.names.get(name.as_str()).cloned();
                known.unwrap_or(Known::Unknown)
            }
            Node::Paren(inner, _) => self.value(inner),
            Node::Neg { operand, .. } => self.value(operand),
            // A cast can cut a number down to 0. Of an address only `i64` keeps each bit: a narrow
            // cast of a float gives its largest number for every address.
            Node::As { expr, ty, .. } => match self.value(expr) {
                Known::Address(places) if matches!(ty, TypeAnn::ScalarI64) => {
                    Known::Address(places)
                }
                Known::Number(_) => Known::Number(false),
                _ => Known::Unknown,
            },
            Node::Binary {
                op: op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod),
                left,
                right,
                ..
            } => {
                // Behind `/`, `%` and `* 256` the result can be one number in every run.
                let keeps = |odd: bool| match op {
                    BinOp::Add | BinOp::Sub => true,
                    BinOp::Mul => odd,
                    _ => false,
                };
                match (self.value(left), self.value(right)) {
                    (Known::Address(places), Known::Number(n))
                    | (Known::Number(n), Known::Address(places))
                        if keeps(n) =>
                    {
                        Known::Address(places)
                    }
                    (Known::Number(_), Known::Number(_)) => Known::Number(false),
                    _ => Known::Unknown,
                }
            }
            _ => Known::Unknown,
        };
        if let Known::Address(places) = &mut known {
            places.push(node.span().start());
        }
        known
    }
}

/// A branch, a loop or a call: a function of the program can have any name, also `println`.
fn stops(node: &Node) -> bool {
    matches!(
        node,
        Node::Call { .. }
            | Node::If { .. }
            | Node::Match { .. }
            | Node::While { .. }
            | Node::For { .. }
            | Node::ForEach { .. }
            | Node::Block { .. }
            | Node::Region { .. }
            | Node::Break { .. }
            | Node::Continue { .. }
            | Node::Try { .. }
            | Node::MethodCall { .. }
            | Node::Assert { .. }
    )
}
