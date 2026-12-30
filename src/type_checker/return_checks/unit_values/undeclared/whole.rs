// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The calls of a power whose result is an integer. `math.pow(a, 3)` with an integer `a` is one. A
//! power of written numbers alone, as `math.pow(2, 3)`, is one where the place of an integer takes
//! it: a parameter, a field, an index, an `i64` beside it, a comparison with a written integer, or a
//! name that such a place reads. In each other place it is a float.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::names::Held;
use super::read::{part_of, typed};
use super::values::Values;
use super::{Facts, find, nerve_walk};
use crate::ast::{BinOp, FnDefData, Literal, MatchArm, Module, Node, Pattern, TypeAnn};
use crate::eval::int_types::Ty;

type At = (usize, usize);

/// The calls of `name` in `module` whose result is an integer.
pub(crate) fn whole_powers(module: &Module, name: &str) -> BTreeSet<At> {
    let facts = Facts::of(module);
    let found = find(&facts, &module.items);
    let (power, calls) = (
        Power {
            facts: &facts,
            name,
        },
        RefCell::default(),
    );
    for (_, def) in &found.defs {
        let places = Places {
            facts: &facts,
            values: Values::of(&facts, def, &found.consts, &found.reads),
            power,
            calls: &calls,
            names: RefCell::default(),
            powers: RefCell::default(),
            whole: RefCell::default(),
        };
        places.function(def);
    }
    for value in found.consts.values() {
        if let Node::Const { ty, value, .. } = value {
            let whole = |ty: &TypeAnn| is_whole(&facts, ty, &[]);
            if ty.as_ref().is_none_or(whole) {
                power.written(value, &mut calls.borrow_mut());
            }
        }
    }
    calls.into_inner()
}

fn is_whole(facts: &Facts<'_>, ty: &TypeAnn, generic: &[String]) -> bool {
    typed(facts, ty, generic).int().is_some()
}

/// The word of the module and the name of the power.
#[derive(Clone, Copy)]
struct Power<'p, 'f, 'a> {
    facts: &'f Facts<'a>,
    name: &'p str,
}

impl Power<'_, '_, '_> {
    /// The arguments of `node`, a call of the power with the word of its module. The bare name may
    /// be a function of the file.
    fn args<'n>(self, node: &'n Node) -> Option<(&'n [Node], At)> {
        match node {
            Node::Call { callee, args, span } if callee == self.name => {
                let at = (span.start(), span.end());
                self.facts.foreign.contains(&at).then_some((args, at))
            }
            _ => None,
        }
    }

    /// Is `node` a written integer, or a power of such ones?
    fn is_written(self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.is_written(inner),
            Node::Lit(literal, _) => matches!(literal, Literal::Int(_)),
            node => match self.args(node) {
                Some((args, _)) => args.iter().all(|arg| self.is_written(arg)),
                None => false,
            },
        }
    }

    /// Add the powers of written integers in `node`, whose value is an integer.
    fn written(self, node: &Node, calls: &mut BTreeSet<At>) {
        nerve_walk::walk(node, &mut |node| match self.args(node) {
            Some((_, at)) if self.is_written(node) => {
                calls.insert(at);
            }
            _ => {}
        });
    }
}

/// The places of one function.
struct Places<'p, 'f, 'a> {
    facts: &'f Facts<'a>,
    values: Values<'f, 'a>,
    power: Power<'p, 'f, 'a>,
    calls: &'p RefCell<BTreeSet<At>>,
    /// The names that the place of an integer reads.
    names: RefCell<BTreeSet<usize>>,
    /// The answers of `has_power` and of `is_whole`, one for each node: a name has many uses.
    powers: Answers,
    whole: Answers,
}

/// What a question said of a node.
type Answers = RefCell<BTreeMap<*const Node, bool>>;

/// The kept answer for `node`, else the one that `ask` gives.
fn once(answers: &Answers, node: &Node, ask: impl FnOnce() -> bool) -> bool {
    let place = std::ptr::from_ref(node);
    if let Some(known) = answers.borrow().get(&place) {
        return *known;
    }
    answers.borrow_mut().insert(place, false);
    let answer = ask();
    answers.borrow_mut().insert(place, answer);
    answer
}

impl<'f, 'a: 'f> Places<'_, 'f, 'a> {
    fn function(&self, def: &'f FnDefData) {
        let result = |value| {
            if let Some(ty) = &def.ret_type {
                self.typed(value, ty, &def.type_params);
            }
        };
        for stmt in &def.body {
            nerve_walk::walk(stmt, &mut |node| match node {
                Node::Return {
                    value: Some(value), ..
                } => result(value),
                node => self.place(node),
            });
        }
        def.body.last().into_iter().for_each(result);
    }

    /// Does the value of `node` come from a power?
    fn has_power(&self, node: &'f Node) -> bool {
        once(&self.powers, node, || {
            let of_name = match self.values.held_by(node) {
                Some((_, Held::Value(of))) => self.has_power(of),
                _ => false,
            };
            let mut has = of_name || self.power.args(node).is_some();
            nerve_walk::for_each_child(node, &mut |child| has = self.has_power(child) || has);
            has
        })
    }

    /// Is the value of `node` an integer whose type a line shows? A power of written integers is
    /// none: its own place decides.
    fn is_whole(&self, node: &'f Node) -> bool {
        once(&self.whole, node, || self.reads_whole(node))
    }

    fn reads_whole(&self, node: &'f Node) -> bool {
        if !self.has_power(node) {
            return self.values.read(node).int().is_some_and(|ty| ty != Ty::Lit);
        }
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.is_whole(inner),
            Node::Binary { left, right, .. } => self.is_whole_of(&[left, right]),
            Node::Lit(..) => match self.values.held_by(node) {
                Some((_, Held::Value(of))) => self.is_whole(of),
                _ => false,
            },
            node => match self.power.args(node) {
                Some((args, _)) => self.is_whole_of(&args.iter().collect::<Vec<_>>()),
                None => false,
            },
        }
    }

    /// Does an operation on `all` give an integer: is one of them such a value, and no one a float?
    fn is_whole_of(&self, all: &[&'f Node]) -> bool {
        let whole = |of: &&'f Node| self.is_whole(of);
        all.iter().any(whole) && all.iter().all(|of| whole(of) || self.power.is_written(of))
    }

    /// `value` goes to a place of the type `ty`.
    fn typed(&self, value: &'f Node, ty: &'f TypeAnn, generic: &[String]) {
        match value {
            Node::ArrayLit { elements, .. } => {
                if let Some(ty) = part_of(self.facts, ty, 0) {
                    elements.iter().for_each(|of| self.typed(of, ty, generic));
                }
            }
            Node::Tuple { elements, .. } => {
                for (at, of) in elements.iter().enumerate() {
                    if let Some(ty) = part_of(self.facts, ty, at) {
                        self.typed(of, ty, generic);
                    }
                }
            }
            _ if is_whole(self.facts, ty, generic) => self.takes(value),
            _ => {}
        }
    }

    /// The place of an integer takes the value of `node`.
    fn takes(&self, node: &'f Node) {
        match node {
            Node::Paren(inner, _)
            | Node::Neg { operand: inner, .. }
            | Node::BitNot { operand: inner, .. } => self.takes(inner),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                left,
                right,
                ..
            }
            | Node::Bitwise { left, right, .. } => {
                self.takes(left);
                self.takes(right);
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.end(stmts),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.end(then_branch);
                self.end(else_branch.as_deref().unwrap_or_default());
            }
            Node::Match { arms, .. } => arms.iter().for_each(|arm| self.takes(&arm.body)),
            Node::Lit(Literal::Ident(_), _) => self.held(node),
            _ if self.power.is_written(node) => {
                self.power.written(node, &mut self.calls.borrow_mut());
            }
            _ => {}
        }
    }

    fn end(&self, stmts: &'f [Node]) {
        stmts.last().into_iter().for_each(|last| self.takes(last));
    }

    /// The place of an integer reads the name `node`: so its `let` with no type is such a place.
    fn held(&self, node: &'f Node) {
        if let Some((at, Held::Value(value))) = self.values.held_by(node) {
            if self.names.borrow_mut().insert(at) {
                self.takes(value);
            }
        }
    }

    /// The places of integers in the form `node` itself.
    fn place(&self, node: &'f Node) {
        match node {
            Node::Let {
                ann: Some(ty),
                value,
                ..
            } => self.typed(value, ty, &[]),
            Node::Assign { value, .. } => {
                // The value and the name have one type.
                match self.values.held_by(node) {
                    Some((_, Held::Typed(ty))) => self.typed(value, ty, &[]),
                    Some((_, Held::Value(first))) if self.is_whole(first) => self.takes(value),
                    Some((_, Held::Value(first))) if self.is_whole(value) => self.takes(first),
                    _ => {}
                }
            }
            Node::IndexAssign { index, value, .. } => {
                self.takes(index);
                if self.is_whole(node) {
                    self.takes(value);
                }
            }
            Node::FieldAssign { value, .. } if self.is_whole(node) => self.takes(value),
            Node::IndexAccess { index, .. } => self.takes(index),
            Node::SliceRange { start, end, .. } | Node::For { start, end, .. } => {
                self.takes(start);
                self.takes(end);
            }
            Node::StructLit { name, fields, .. } => {
                for field in fields {
                    if let Some(ty) = self.facts.fields.get(&(&**name, &*field.name)) {
                        self.typed(&field.value, ty, &[]);
                    }
                }
            }
            Node::Print { args, .. } => args.iter().for_each(|arg| self.takes(arg)),
            Node::Call { callee, args, .. } => self.call(node, callee, args),
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } => self.method(receiver, method, args),
            Node::Bitwise { left, right, .. } => {
                self.takes(left);
                self.takes(right);
            }
            Node::Binary {
                op, left, right, ..
            } => self.beside(*op, left, right),
            Node::ArrayLit { elements, .. } if elements.iter().any(|of| self.is_whole(of)) => {
                elements.iter().for_each(|of| self.takes(of));
            }
            Node::Match {
                scrutinee, arms, ..
            } if arms.iter().any(asks_integer) => self.takes(scrutinee),
            _ => {}
        }
    }

    /// Each side of an operation has the type of the other one. A comparison with a written integer
    /// is one of integers.
    fn beside(&self, op: BinOp, left: &'f Node, right: &'f Node) {
        let compares = !matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
        );
        let whole = |node: &'f Node| self.is_whole(node) || compares && is_number(node);
        if whole(left) {
            self.takes(right);
        }
        if whole(right) {
            self.takes(left);
        }
    }

    fn call(&self, node: &'f Node, callee: &str, args: &'f [Node]) {
        if let Some((_, at)) = self.power.args(node) {
            // One integer argument makes it a power of integers, and so its other arguments.
            if self.is_whole(node) {
                self.calls.borrow_mut().insert(at);
                args.iter().for_each(|arg| self.takes(arg));
            }
            return;
        }
        for def in self.facts.fns.get(&("", callee)).into_iter().flatten() {
            for (arg, param) in args.iter().zip(&def.params) {
                self.typed(arg, &param.ty, &def.type_params);
            }
        }
    }

    fn method(&self, receiver: &'f Node, method: &str, args: &'f [Node]) {
        match method {
            "get" | "remove" => args.iter().for_each(|arg| self.takes(arg)),
            "push" | "insert" | "contains" | "unwrap_or" if self.values.holds_whole(receiver) => {
                args.iter().for_each(|arg| self.takes(arg));
            }
            _ => {}
        }
    }
}

/// Is `node` a written integer?
fn is_number(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_number(inner),
        node => matches!(node, Node::Lit(Literal::Int(_), _)),
    }
}

/// Does the arm ask for a written integer?
fn asks_integer(arm: &MatchArm) -> bool {
    matches!(arm.pattern, Pattern::Literal(Literal::Int(_)))
}
