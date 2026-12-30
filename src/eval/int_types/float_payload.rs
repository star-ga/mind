// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A float that meets the payload of an `Option` or a `Result` in a build.
//!
//! The payload of a built-in sum always holds an integer (a float payload does not build), and
//! it is read as one, whatever type is declared for it. A value of a `match` or an `if` with such
//! a read in one branch and a float in another one gave the bits of the float as the number,
//! with no message. So the build makes the payload side a float where the two meet: in such a
//! branch, at a `let` or an assignment of a float, under an operator, and for `unwrap_or` with a
//! float default. What can not be written so is refused by name. The tree evaluator is right
//! already, and this pass writes nothing for it.
//!
//! shortcut: a write in a loop outside a branch, and a payload that passes through a field or
//! an element, are not followed. Upgrade path: the type of a payload in the back end.

use std::collections::{HashMap, HashSet};

mod leaves_float;

use super::ty::{Int, Ty, is_float, payload};
use super::{Engine, Typer};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::eval::sum_methods::Family;

/// The name of the refusal (`lower_entry::refuse`).
pub(crate) const WHAT: &str = "a float beside the payload of an Option or a Result";

pub(super) type Key = (usize, usize);

/// What one typed value is, for a branch that must become a float.
#[derive(Clone, Copy)]
enum Leaf {
    /// A payload or an integer.
    Integer { unsigned: bool },
    /// A float, `single` for an `f32`.
    Float { single: bool },
    /// It leaves its block.
    Never,
}

#[derive(Default)]
pub(super) struct State {
    /// The literals that an `f32` rounds in another way (`floats::single`).
    pub(super) rounded: super::floats::single::Rounded,
    /// Is the value that was typed last the read of a payload?
    last: bool,
    /// The number of branches around the statement.
    pub(super) branch: u32,
    /// The methods of an `Option` or a `Result` that give a payload, by their span.
    calls: HashSet<Key>,
    leaves: HashMap<Key, Leaf>,
    /// The `unwrap_or` calls with a float default: a `Result`, and the float type.
    defaults: HashMap<Key, (bool, bool, bool)>,
    /// The `let` that was typed last made a payload a float.
    converted: bool,
    /// The values that became a float here, by their span; `true`: a fraction is written for it.
    made: HashMap<Key, bool>,
    /// The names of such a `let` that an assignment writes too.
    assigned: HashSet<String>,
    /// What a calculation reads out of a list of floats that grows (`floats::held`).
    pub(super) held: super::floats::held::State,
}

/// What the branches of one value hold.
#[derive(Default)]
pub(super) struct Sides {
    payload: bool,
    float: bool,
    single: bool,
}

pub(super) fn key(node: &Node) -> Key {
    (node.span().start(), node.span().end())
}

fn single(ty: &Ty) -> bool {
    matches!(ty, Ty::Is(TypeAnn::ScalarF32))
        || matches!(ty, Ty::Is(TypeAnn::Named(name)) if name == "f32")
}

fn width(single: bool) -> TypeAnn {
    if single {
        TypeAnn::ScalarF32
    } else {
        TypeAnn::ScalarF64
    }
}

/// A float default that a `match` arm may evaluate in the place of the argument.
fn plain(node: &Node) -> bool {
    match node {
        Node::Lit(..) => true,
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => plain(inner),
        Node::As { expr, .. } => plain(expr),
        _ => false,
    }
}

impl Typer<'_> {
    fn reads_payload(&self, node: &Node) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|b| b.payload),
            Node::Paren(inner, _) => self.reads_payload(inner),
            Node::MethodCall { span, .. } => self.float.calls.contains(&(span.start(), span.end())),
            Node::Try { .. } => true,
            _ => false,
        }
    }

    /// A float that is no payload.
    fn plain_float(payload: bool, ty: &Ty) -> bool {
        !payload && matches!(ty, Ty::Is(ty) if is_float(ty))
    }

    /// Make the value of `node` a float of the width `single`; `false` when it can not be.
    fn make_float(&mut self, node: &mut Node, single: bool) -> bool {
        if self.engine != Engine::Lowering {
            return true;
        }
        let last = |list: &mut Vec<Node>, typer: &mut Self| {
            list.last_mut().is_some_and(|n| typer.make_float(n, single))
        };
        match node {
            Node::Paren(inner, _) => self.make_float(inner, single),
            Node::Block { stmts, .. } => last(stmts, self),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => last(then_branch, self) & last(other, self),
            Node::Match { arms, .. } => {
                (arms.iter_mut()).all(|arm| self.make_float(&mut arm.body, single))
            }
            Node::As { ty, .. } if is_float(ty) => true,
            leaf => match self.float.leaves.get(&key(leaf)).copied() {
                Some(Leaf::Never) => true,
                Some(Leaf::Float { single: own }) => {
                    if single && !own {
                        self.cast(leaf, &width(true));
                    }
                    true
                }
                Some(Leaf::Integer { unsigned }) => {
                    if unsigned {
                        self.show_unsigned(leaf);
                    }
                    self.cast(leaf, &width(single));
                    true
                }
                None => false,
            },
        }
    }

    /// Note what `node`, typed just now as `ty`, holds, and write what its place needs.
    pub(super) fn payload_after(&mut self, node: &mut Node, ty: &mut Ty, want: Option<&TypeAnn>) {
        self.payload_default(node, ty);
        self.built(node, ty, want);
        match node {
            Node::Let { name, value, .. } => {
                let payload = std::mem::take(&mut self.float.last);
                let whole = std::mem::take(&mut self.float.converted).then_some(false);
                let converted = whole
                    .or_else(|| self.float.made.get(&key(value)).copied())
                    .filter(|_| !self.float.assigned.contains(name.as_str()));
                self.mark(name, |bound| {
                    (bound.payload, bound.converted) = (payload, converted)
                });
            }
            Node::Paren(..) | Node::Block { .. } | Node::If { .. } | Node::Match { .. } => {}
            Node::Ref { .. } | Node::Region { .. } => {}
            node => {
                self.float.last = self.reads_payload(node);
                let unsigned = ty.int() == Some(Int::U64);
                let leaf = if *ty == Ty::Never {
                    Leaf::Never
                } else if Self::plain_float(self.float.last, ty) {
                    Leaf::Float { single: single(ty) }
                } else if self.float.last || *ty == Ty::Lit || ty.int().is_some() {
                    Leaf::Integer { unsigned }
                } else {
                    return;
                };
                self.float.leaves.insert(key(node), leaf);
            }
        }
    }

    /// One branch of a value, of type `ty`, typed just now.
    pub(super) fn side(&self, sides: &mut Sides, ty: &Ty) {
        if *ty != Ty::Never {
            sides.payload |= self.float.last;
            sides.float |= Self::plain_float(self.float.last, ty);
            sides.single |= single(ty);
        }
    }

    /// The value of the branches `values`; `read`: something takes it.
    pub(super) fn joined<'n>(
        &mut self,
        sides: Sides,
        read: bool,
        span: Span,
        values: impl Iterator<Item = &'n mut Node>,
    ) -> Option<Ty> {
        self.float.last = sides.payload;
        if !(read && sides.payload && sides.float) {
            return None;
        }
        self.float.last = false;
        let mut values: Vec<&mut Node> = values.collect();
        if self.engine == Engine::Lowering {
            let written = values.iter().any(|value| self.has_written_fraction(value));
            let at = (span.start(), span.end());
            self.float.made.entry(at).or_insert(written);
        }
        let all = (values.iter_mut()).all(|n| self.make_float(n, sides.single));
        if !all {
            self.decls.refuse(span, WHAT);
        }
        Some(Ty::Is(width(sides.single)))
    }

    /// The method of a sum that gives a payload, with the argument that was typed last.
    pub(super) fn payload_call(&mut self, of: &Ty, method: &str, arg: Option<&Ty>, span: Span) {
        let gives = matches!(method, "unwrap" | "expect" | "unwrap_or" | "unwrap_err");
        if !gives || !of.is_sum() {
            return;
        }
        let at = (span.start(), span.end());
        if let (false, "unwrap_or", Some(arg)) = (self.float.last, method, arg) {
            if Self::plain_float(false, arg) {
                let held = payload(of, 0);
                let result =
                    matches!(of, Ty::Is(TypeAnn::Generic { name, .. }) if name == "Result");
                let unsigned = held.int() == Some(Int::U64);
                let narrow = single(arg) || single(&held);
                self.float.defaults.insert(at, (result, narrow, unsigned));
                return;
            }
        }
        self.float.calls.insert(at);
    }

    /// `o.unwrap_or(F)` with a float `F` is `match o { Some(x) => x as f64, None => F }`.
    fn payload_default(&mut self, node: &mut Node, ty: &mut Ty) {
        let Node::MethodCall { args, span, .. } = node else {
            return;
        };
        let (span, at) = (*span, (span.start(), span.end()));
        let Some(&(result, narrow, unsigned)) = self.float.defaults.get(&at) else {
            return;
        };
        *ty = Ty::Is(width(narrow));
        if self.engine != Engine::Lowering {
            return;
        }
        if !args.first().is_some_and(plain) {
            self.decls.refuse(span, WHAT);
            return;
        }
        let written = args
            .first()
            .is_some_and(|arg| self.has_written_fraction(arg));
        let Node::MethodCall {
            receiver, mut args, ..
        } = std::mem::replace(node, Node::Lit(Literal::Int(0), span))
        else {
            return;
        };
        let name = format!("__float_side_{}_{}", at.0, at.1);
        let mut value = Node::Lit(Literal::Ident(name.clone()), span);
        if unsigned {
            self.cast(&mut value, &TypeAnn::Named("u64".to_string()));
        }
        self.cast(&mut value, &width(narrow));
        let mut other = args.remove(0);
        if narrow {
            self.round_once(&mut other);
            self.cast(&mut other, &width(true));
        }
        let arm = |family: Family, success: bool, args: Vec<Pattern>, body: Node| {
            let path = match (family, success) {
                (Family::Result, true) => "Result::Ok",
                (Family::Result, false) => "Result::Err",
                (Family::Option, true) => "Option::Some",
                (Family::Option, false) => "Option::None",
            };
            let path = path.to_string();
            let pattern = Pattern::EnumVariant { path, args };
            MatchArm {
                pattern,
                guard: None,
                body,
                span,
            }
        };
        let family = if result {
            Family::Result
        } else {
            Family::Option
        };
        let rest = if result {
            vec![Pattern::Wildcard]
        } else {
            Vec::new()
        };
        self.float.made.entry(at).or_insert(written);
        *node = Node::Match {
            scrutinee: receiver,
            arms: vec![
                arm(family, true, vec![Pattern::Ident(name)], value),
                arm(family, false, rest, other),
            ],
            span,
        };
        self.float.last = false;
    }

    /// A `let` of the float type `declared`: a payload that is its value becomes a float.
    pub(super) fn payload_declared(&mut self, value: &mut Node, declared: &TypeAnn, ty: &mut Ty) {
        if self.float.last && is_float(declared) && self.engine == Engine::Lowering {
            if !self.make_float(value, single(&Ty::Is(declared.clone()))) {
                self.decls.refuse(value.span(), WHAT);
            }
            *ty = Ty::Is(declared.clone());
            (self.float.last, self.float.converted) = (false, true);
        }
    }

    /// The operand of `-x`, of type `ty`: a payload of a float becomes one.
    pub(super) fn payload_negated(&mut self, operand: &mut Node, ty: &Ty) {
        let float = matches!(ty, Ty::Is(ty) if is_float(ty));
        if float && self.reads_payload(operand) && !self.make_float(operand, single(ty)) {
            self.decls.refuse(operand.span(), WHAT);
        }
    }

    /// The two operands of an operator: a payload beside a float becomes one.
    pub(super) fn payload_beside(&mut self, nodes: [&mut Node; 2], tys: [&mut Ty; 2], span: Span) {
        let [l, r] = nodes;
        let [lt, rt] = tys;
        let (a, b) = (self.reads_payload(l), self.reads_payload(r));
        let (node, ty, other, other_ty) = if a && Self::plain_float(b, rt) {
            (l, lt, r, rt)
        } else if b && Self::plain_float(a, lt) {
            (r, rt, l, lt)
        } else {
            return;
        };
        let narrow = single(ty) || single(other_ty);
        if !self.make_float(node, narrow) || (narrow && !self.make_float(other, narrow)) {
            self.decls.refuse(span, WHAT);
        }
        (*ty, *other_ty) = (Ty::Is(width(narrow)), Ty::Is(width(narrow)));
    }

    /// The assignment of a value of type `ty`, typed just now, to `name`.
    pub(super) fn payload_written(
        &mut self,
        name: &str,
        place: &Ty,
        ty: &mut Ty,
        value: &mut Node,
    ) {
        let payload = self.float.last;
        let (held, converted) = self
            .bound(name)
            .map_or((false, false), |b| (b.payload, b.converted.is_some()));
        // A print before this write must not take the name as an integer: type the body again.
        if converted && self.float.assigned.insert(name.to_string()) {
            self.again = true;
        }
        if payload && Self::plain_float(held, place) {
            if !self.make_float(value, single(place)) {
                self.decls.refuse(value.span(), WHAT);
            }
            *ty = place.clone();
            self.float.last = false;
        } else if self.float.branch == 0 {
            self.mark(name, |bound| bound.payload = payload);
        } else if held && Self::plain_float(payload, ty) {
            self.decls.refuse(value.span(), WHAT);
        }
    }
}
