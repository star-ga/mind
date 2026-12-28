// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number that goes into a place of the type `bool` is `n != 0` there, in both engines.
//!
//! A `bool` runs as 0 or 1, and `b == true`, `a == b`, a `match` and a print read that number. An
//! integer went in as it is, so 4 was neither true nor false. The checker warns at each such place
//! (`string_equality::kinds::number_class`).

use super::super::{Engine, Typer, lowering_table};
use crate::ast::{BinOp, Literal, Module, Node, Span, TypeAnn};
use crate::eval::int_types::ty::Ty;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::opt::fold::const_int;

fn is_bool(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::ScalarBool) || matches!(ty, TypeAnn::Named(name) if name == "bool")
}

/// Does `node` give 0 or 1 whatever its operands are?
fn is_truth(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_truth(inner),
        Node::Logical { .. } | Node::Not { .. } | Node::Lit(Literal::Int(0 | 1), _) => true,
        Node::Binary { op, .. } => matches!(
            op,
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge
        ),
        _ => false,
    }
}

/// Is `node` an operator on numbers? Its result can be another number than 0 and 1.
fn calculates(node: &Node) -> bool {
    match node {
        #[cfg(feature = "std-surface")]
        Node::Bitwise { .. } => true,
        Node::Neg { .. } | Node::BitNot { .. } => true,
        Node::Paren(inner, _) => calculates(inner),
        Node::Binary { op, .. } => matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
        ),
        _ => false,
    }
}

/// Is `node` arithmetic? A bit operator of two `bool`s gives 0 or 1.
fn adds(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => adds(inner),
        #[cfg(feature = "std-surface")]
        Node::Bitwise { .. } => false,
        node => calculates(node),
    }
}

impl Typer<'_> {
    /// `value` goes into a place of the type `place`.
    pub(in super::super) fn truth_place(&mut self, value: &mut Node, place: &TypeAnn) {
        if self.engine != Engine::Updates && is_bool(&self.decls.resolve(place)) {
            self.as_truth(value);
        }
    }

    /// [`Self::truth_place`] for the result of a function, of the type `ty`: the names of the body are
    /// closed here, so a second look at `value` finds no type.
    pub(in super::super) fn truth_result(&mut self, value: &mut Node, ty: &Ty, place: &TypeAnn) {
        let gives = !matches!(value, Node::Return { .. }) && ty.int().is_some();
        if self.engine != Engine::Updates && gives && is_bool(&self.decls.resolve(place)) {
            self.write_truth(value);
        }
    }

    fn as_truth(&mut self, value: &mut Node) {
        if is_truth(value) {
            return;
        }
        // The value is typed already: a copy gives the type once more. `true + true` is 2.
        let number = match self.expr(&mut value.clone()) {
            Ty::Is(ty) if is_bool(&ty) => adds(value),
            Ty::Lit => calculates(value) || const_int(value).is_some_and(|n| !matches!(n, 0 | 1)),
            ty => ty.int().is_some(),
        };
        if !number {
            return Self::ends(value)
                .into_iter()
                .for_each(|end| self.as_truth(end));
        }
        self.write_truth(value);
    }

    fn write_truth(&mut self, value: &mut Node) {
        let span = value.span();
        let zero = Node::Lit(Literal::Int(0), span);
        let number = std::mem::replace(value, Node::Lit(Literal::Int(0), span));
        *value = Node::Binary {
            op: BinOp::Ne,
            left: Box::new(number),
            right: Box::new(zero),
            span,
        };
        self.changed = true;
    }
}

/// The numbers in the functions of `module` that this file compares with 0, by their place in the
/// text: a compiler that reads the text and not the tree gets the comparison there. A value with
/// branches has a place for each end that is not a comparison; one of them can be a `bool`.
pub(crate) fn truth_places(module: &Module) -> Vec<Vec<Span>> {
    let aliases = LocalTypeAliases::new(&module.items);
    let _aliases = aliases.install();
    crate::eval::callees::install(module, &aliases);
    let (typed, _) = lowering_table(module).elaborate(module);
    let mut found = Vec::new();
    let functions = typed.iter().flat_map(|module| &module.items);
    for item in functions.filter(|item| matches!(item, Node::FnDef(..))) {
        crate::type_checker::nerve_walk::walk(item, &mut |node| {
            if let Node::Binary {
                op: BinOp::Ne,
                left,
                right,
                span,
            } = node
            {
                // The 0 that `write_truth` makes stands at the place of the number.
                if matches!(**right, Node::Lit(Literal::Int(0), at) if at == *span) {
                    let mut ends = Vec::new();
                    number_ends(left, &mut ends);
                    found.push(ends);
                }
            }
        });
    }
    found.sort_by_key(|ends| ends.first().map(|at| (at.start(), at.end())));
    found.dedup();
    found
}

/// The numbers that `value` gives: those at the ends of its branches when it has some.
fn number_ends(value: &Node, found: &mut Vec<Span>) {
    match value {
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => {
            for end in then_branch.last().into_iter().chain(other.last()) {
                number_ends(end, found);
            }
        }
        Node::Block { stmts, .. } => stmts.iter().last().into_iter().for_each(|end| {
            number_ends(end, found);
        }),
        Node::Return { .. } => {}
        value if is_truth(value) => {}
        value => found.push(value.span()),
    }
}
