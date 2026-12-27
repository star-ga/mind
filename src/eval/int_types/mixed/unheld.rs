// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number or a value that the type of its place does not hold, where no program wrote that type: beside
//! a value made of a counter (`counted`), which has the type of the bounds, and in a payload whose
//! type a later value gives. Its low bits would be another number, without a word.
//!
//! A counter was an `i64` for a long time, so `i * 1000` with `for i in 0..n` and an `n: u8` stands in
//! programs. A value of a declared narrow type keeps its rules.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use std::collections::{BTreeMap, HashSet};

use super::counted::{Made, is_arithmetic};
use super::{State, noted};
use crate::ast::{BinOp, Literal, Module, Node, Span, TypeAnn};
use crate::eval::int_types::decls::Declared;
use crate::eval::int_types::ty::{Int, Ty, above_i64, element, int_of, payload};
use crate::eval::int_types::{Bound, Engine, Typer};
use crate::opt::fold::const_int;
use crate::type_checker::binop_display;
use crate::type_checker::nerve_walk::any;

/// What does not fit.
#[derive(Clone)]
pub(crate) enum What {
    Number(i128),
    /// A value of this type.
    Type(String),
    /// The minus in front of the place.
    Minus,
    /// A difference that can be below 0. It wraps by the rule of its type: a warning.
    Below,
}

/// What to write in place of it.
#[derive(Clone)]
pub(crate) enum Form {
    /// A cast of the operand at `other`, which stands on the left of `op` or on the right.
    Operand {
        other: Span,
        op: &'static str,
        left: bool,
    },
    /// A cast of the argument or the element at this place.
    Beside(Span),
    /// The type at the `let` of the variable.
    Let,
    /// A cast of the other payload.
    Payload,
}

/// A refused place, and the type that does not hold it.
#[derive(Clone)]
pub(crate) struct Unheld {
    pub(crate) span: Span,
    pub(crate) what: What,
    pub(crate) ty: String,
    pub(crate) form: Form,
}

/// The places of the functions that are typed, and of the pass that runs.
#[derive(Default)]
pub(crate) struct Places {
    /// The type check asks: a lowering notes nothing.
    asked: bool,
    kept: BTreeMap<(usize, usize), Unheld>,
    pass: BTreeMap<(usize, usize), Unheld>,
    /// The `let` of each variable that gets a counter later.
    made: HashSet<Span>,
}

impl Places {
    pub(super) fn asked(&self) -> bool {
        self.asked
    }

    /// A pass over the body of a function begins: a later value may have given another type.
    pub(crate) fn pass(&mut self) {
        self.pass.clear();
    }

    /// The last pass over the body is done.
    pub(crate) fn keep(&mut self) {
        self.kept.append(&mut self.pass);
    }

    fn forget_sum(&mut self, value: &Node) {
        match value {
            Node::Paren(inner, _) => self.forget_sum(inner),
            Node::Binary {
                op: BinOp::Add | BinOp::Sub | BinOp::Mul,
                left,
                right,
                ..
            } => {
                for side in [left, right] {
                    let at = (side.span().start(), side.span().end());
                    let mixed = |place: &Unheld| {
                        matches!(
                            (&place.what, &place.form),
                            (What::Type(_), Form::Operand { .. })
                        )
                    };
                    if self.pass.get(&at).is_some_and(mixed) {
                        self.pass.remove(&at);
                    }
                    self.forget_sum(side);
                }
            }
            _ => {}
        }
    }

    /// Does the variable of the `let` at `at` get a counter later?
    pub(crate) fn is_made(&self, at: Span) -> bool {
        self.made.contains(&at)
    }
}

/// The name of an integer type.
fn name_of(int: Int) -> String {
    let sign = if int.holds(-1) { "i" } else { "u" };
    format!("{sign}{}", int.bits())
}

/// The number that `node` of the type `own` writes. The word of a literal above `i64::MAX` is negative.
fn literal(node: &Node, own: &Ty) -> Option<i128> {
    let number = const_int(node).filter(|_| *own == Ty::Lit)?;
    Some(match above_i64(node) {
        true => (number as u64).into(),
        false => number.into(),
    })
}

/// Why a value of the type `ty`, which `node` gives, does not fit into a place of the type `int`. An
/// `i64` is what a counter always was: a value beside it keeps its rules.
fn misfit(node: &Node, ty: &Ty, int: Int) -> Option<What> {
    if int == Int::Wide {
        return None;
    }
    if let Some(n) = literal(node, ty) {
        return (!int.holds(n)).then_some(What::Number(n));
    }
    let from = ty.int()?;
    (int.join(from) != Some(int)).then(|| What::Type(name_of(from)))
}

impl Typer<'_> {
    fn refuse_unheld(&mut self, node: &Node, what: What, int: Int, form: Form) {
        let span = node.span();
        let ty = name_of(int);
        let at = (span.start(), span.end());
        let place = Unheld {
            span,
            what,
            ty,
            form,
        };
        self.mixed.unheld.pass.entry(at).or_insert(place);
    }

    /// `sides` stand beside each other under `op`, and `made` says which of them is made of a counter.
    pub(in crate::eval::int_types) fn unheld_operand(
        &mut self,
        op: BinOp,
        sides: [(&Node, &Ty); 2],
        made: [Made; 2],
    ) {
        for (at, beside) in [(0, 1), (1, 0)] {
            let ((node, own), (other, ty)) = (sides[at], sides[beside]);
            let Some(int) = ty.int().filter(|_| made[beside] != Made::Without) else {
                continue;
            };
            let first = beside == 0;
            let below = op == BinOp::Sub
                && !int.holds(-1)
                && literal(node, own).is_some_and(|n| n > 0 || !first);
            let below = below.then_some(What::Below);
            let Some(what) = misfit(node, own, int).or(below) else {
                continue;
            };
            let told = !matches!(what, What::Type(_));
            // The wider type of two gives the result, but no type holds a `u64` and a signed one.
            let mixed = is_arithmetic(op) && own.int().is_some_and(|own| int.join(own).is_none());
            // The variable never comes to a number that its type does not hold: a loop has no end.
            let stays = !is_arithmetic(op) && made[beside] == Made::OfVariable && int != Int::U64;
            let form = match stays {
                true => Form::Let,
                false => Form::Operand {
                    other: other.span(),
                    op: binop_display(&op),
                    left: first,
                },
            };
            if told || mixed || stays {
                self.refuse_unheld(node, what, int, form);
            }
        }
    }

    /// `value` goes into an `i64`. The bits of a sum of a `u64` and an `i64` are right there: no calculation
    /// and no comparison reads its sign before.
    pub(in crate::eval::int_types) fn unheld_placed(&mut self, value: &Node, place: &TypeAnn) {
        if int_of(place) == Some(Int::Wide) && !self.mixed.unheld.pass.is_empty() {
            self.mixed.unheld.forget_sum(value);
        }
    }

    /// The bounds of a range: the counter has the type of the one that is no literal.
    pub(in crate::eval::int_types) fn unheld_bound(
        &mut self,
        start: (&Node, &Ty),
        end: (&Node, &Ty),
    ) {
        if !self.mixed.unheld.asked {
            return;
        }
        for ((node, own), (other, ty), left) in [(start, end, false), (end, start, true)] {
            let (Some(n), Some(int)) = (literal(node, own), ty.int()) else {
                continue;
            };
            // `mixed_range` reads a number below 0 beside a `u64` as it is.
            if int == Int::U64 && n < 0 {
                continue;
            }
            if let Some(what) = misfit(node, own, int) {
                let (other, op) = (other.span(), "..");
                self.refuse_unheld(node, what, int, Form::Operand { other, op, left });
            }
        }
    }

    /// The minus of a value of the type `ty`: no unsigned type holds a number below 0.
    pub(in crate::eval::int_types) fn unheld_minus(&mut self, operand: &Node, ty: &Ty, made: Made) {
        if let Some(int) = ty
            .int()
            .filter(|int| made != Made::Without && !int.holds(-1))
        {
            let form = Form::Beside(operand.span());
            self.refuse_unheld(operand, What::Minus, int, form);
        }
    }

    /// `value` of the type `ty` goes into the variable `target`.
    pub(in crate::eval::int_types) fn unheld_assign(
        &mut self,
        target: &Bound,
        value: &Node,
        ty: &Ty,
        made: Made,
    ) {
        if let (Some((at, 0)), true) = (target.from, made != Made::Without) {
            self.again |= self.mixed.unheld.made.insert(at);
        }
        if target.counter {
            self.unheld_into(value, ty, &target.ty);
        }
    }

    /// `value` of the type `ty` goes into a place of the type `place` in a variable that starts with a
    /// counter: the variable itself, or an element or a part of it.
    pub(in crate::eval::int_types) fn unheld_into(&mut self, value: &Node, ty: &Ty, place: &Ty) {
        if !self.mixed.unheld.asked {
            return;
        }
        match (value, place, ty) {
            (Node::Paren(inner, _), ..) => self.unheld_into(inner, ty, place),
            (
                Node::Tuple { elements, .. },
                Ty::Is(TypeAnn::Tuple { elements: places }),
                Ty::Is(TypeAnn::Tuple { elements: types }),
            ) => {
                for ((part, place), ty) in elements.iter().zip(places).zip(types) {
                    self.unheld_into(part, &Ty::of(ty), &Ty::of(place));
                }
            }
            _ => {
                if let Some(int) = place.int() {
                    if let Some(what) = misfit(value, ty, int) {
                        self.refuse_unheld(value, what, int, Form::Let);
                    }
                }
            }
        }
    }

    /// `value` goes into an element of `list` of the type `of`, which is made of a counter.
    pub(in crate::eval::int_types) fn unheld_element(
        &mut self,
        value: &Node,
        ty: &Ty,
        of: &Ty,
        made: Made,
    ) {
        if made != Made::Without {
            self.unheld_into(value, ty, &element(of.clone()));
        }
    }

    /// The values `nodes` have one type, and `made` says which of them are made of a counter.
    pub(in crate::eval::int_types) fn unheld_beside(
        &mut self,
        nodes: &[&Node],
        types: &[Ty],
        made: &[Made],
    ) {
        for beside in (0..nodes.len()).filter(|at| made[*at] != Made::Without) {
            let Some(int) = types[beside].int() else {
                continue;
            };
            for at in (0..nodes.len()).filter(|at| *at != beside) {
                if let Some(what) = misfit(nodes[at], &types[at], int) {
                    let form = Form::Beside(nodes[beside].span());
                    self.refuse_unheld(nodes[at], what, int, form);
                }
            }
        }
    }

    /// The arguments of a generic function that stand for one type parameter have one type.
    pub(in crate::eval::int_types) fn unheld_arguments(
        &mut self,
        found: &Declared,
        args: &[Node],
        types: &[Ty],
        made: &[Made],
    ) {
        if made.iter().all(|made| *made == Made::Without) {
            return;
        }
        for name in &found.type_params {
            let is = |at: &usize| matches!(found.params.get(*at), Some(TypeAnn::Named(of)) if of == name);
            let all: Vec<usize> = (0..args.len()).filter(is).collect();
            let nodes: Vec<&Node> = all.iter().map(|at| &args[*at]).collect();
            let types: Vec<Ty> = all.iter().map(|at| types[*at].clone()).collect();
            let made: Vec<Made> = all.iter().map(|at| made[*at]).collect();
            self.unheld_beside(&nodes, &types, &made);
        }
    }

    /// Each literal payload in `value`, which goes into a name of the type `ty`.
    pub(in crate::eval::int_types) fn unheld_payload(&mut self, value: &Node, ty: &Ty) {
        if !self.mixed.unheld.asked || self.engine != Engine::Lowering {
            return;
        }
        for end in ends(value) {
            let Node::Call { callee, args, .. } = end else {
                continue;
            };
            let at = match callee.rsplit("::").next() {
                Some("Some" | "Ok") => 0,
                Some("Err") => 1,
                _ => continue,
            };
            if let (Some(part), Some(int)) = (args.first(), payload(ty, at).int()) {
                if let Some(what) = misfit(part, &Ty::Lit, int) {
                    self.refuse_unheld(part, what, int, Form::Payload);
                }
            }
        }
    }

    /// `value` has a payload of the type `new` where the ones before have the type `before`, and no
    /// integer type holds both.
    pub(in crate::eval::int_types) fn two_payloads(&mut self, value: &Node, before: Int, new: Int) {
        if self.mixed.unheld.asked {
            let what = What::Type(name_of(new));
            self.refuse_unheld(value, what, before, Form::Payload);
        }
    }
}

/// The expressions that give a group, a block, an `if` or a `match` its value.
fn ends(value: &Node) -> Vec<&Node> {
    fn list(stmts: &[Node]) -> Vec<&Node> {
        stmts.last().map(ends).unwrap_or_default()
    }
    match value {
        Node::Paren(inner, _) => ends(inner),
        Node::Block { stmts, .. } => list(stmts),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => [list(then_branch), list(other)].concat(),
        Node::Match { arms, .. } => arms.iter().flat_map(|arm| ends(&arm.body)).collect(),
        other => vec![other],
    }
}

/// Is `node` the bound of a range that is an `i64` by its form?
fn is_wide(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_wide(inner),
        Node::Lit(Literal::Int(n), _) => *n >= 0,
        Node::Neg { operand, .. } => is_wide(operand),
        Node::MethodCall { method, .. } => matches!(method.as_str(), "len" | "length"),
        Node::Call { callee, .. } => callee.ends_with("_len"),
        _ => false,
    }
}

/// Is `value` a sum that does not say each payload?
fn opens_a_sum(value: &Node) -> bool {
    match value {
        Node::Paren(inner, _) => opens_a_sum(inner),
        Node::Lit(Literal::Ident(name), _) => matches!(name.as_str(), "None" | "Option::None"),
        Node::Call { callee, .. } => {
            matches!(callee.rsplit("::").next(), Some("Some" | "Ok" | "Err"))
        }
        _ => false,
    }
}

/// Each such place of `module`.
pub(crate) fn unheld_places(module: &Module) -> Vec<Unheld> {
    let asks = |node: &Node| match node {
        Node::For { start, end, .. } => !is_wide(start) || !is_wide(end),
        Node::Let {
            mutable: true,
            ann: None,
            value,
            ..
        } => opens_a_sum(value),
        _ => false,
    };
    // Only such a function is typed here: every other one pays for this walk alone.
    if !module.items.iter().any(|item| any(item, &asks)) {
        return Vec::new();
    }
    let asked = |at: usize| any(&module.items[at], &asks);
    let mut state = State::default();
    state.unheld.asked = true;
    let found = noted(module, &asked, state).unheld;
    found.kept.into_values().collect()
}
