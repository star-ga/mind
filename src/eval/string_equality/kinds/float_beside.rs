// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `let k = v[0] / v[1] * 10;` with `v: array<f64>`: the name holds the whole number, as in 0.10.8.
//!
//! No build stores a float in a list that grows, so a calculation with its elements is one of
//! integers, and a name without a type is that integer (`int_types::floats::held`). Beside another
//! float, or at the place of one, it is refused by name: 0.10.8 built no such program, and the
//! integer has lost the part behind the point. `let k: f64 = ..` holds the float.

use super::super::facts::{Bound, Decls, Env, Fact, site};
use super::number_class::{Of, WHOLE};
use super::two_kinds::is_marked;
use super::{Aside, Num};
use crate::ast::{BinOp, Literal, Node, TypeAnn};

/// The two marks of a name: it holds such a whole number, or an element of a list of floats.
const WHOLE_MARK: &str = "@whole";
const HELD_MARK: &str = "@held";

/// Has `name` the mark `kind`? The mark alone stands in `env` too, when any name has it: a program
/// without a list of floats asks for no key of a name.
fn has_mark(kind: &str, name: &str, env: &Env) -> bool {
    env.contains_key(kind) && is_marked(&format!("{kind} {name}"), name, env)
}

/// Is `node` a calculation? Only one is asked for its parts: the fact of another value, as of a list
/// of variants, is judged where it stands and not a second time.
fn is_calculation(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_calculation(inner),
        Node::Neg { .. } => true,
        Node::Binary { op, .. } => matches!(
            op,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod
        ),
        _ => false,
    }
}

fn mark(env: &mut Env, name: &String, kind: &str) {
    let bound = Bound {
        fact: Fact::Any,
        site: Some((site(name), false)),
        shape: None,
    };
    env.insert_new(kind, bound.clone());
    env.insert(format!("{kind} {name}"), bound);
}

fn without_floats(fact: &Fact) -> bool {
    match fact {
        Fact::Elems(of, _) | Fact::Map(of, _) => without_floats(of),
        fact => matches!(Of::fact(fact), Some(Of::Integer | Of::Truth)),
    }
}

impl Decls {
    /// The fact of a name without a type that gets `value`, which has `fact`.
    pub(in super::super) fn named_fact(
        &self,
        name: &String,
        fact: Fact,
        value: &Node,
        env: &Env,
    ) -> Fact {
        let float = self.contradicted.float_stores.contains(&site(name));
        let open = !float && is_calculation(value) && fact.is_number() && Of::fact(&fact).is_none();
        match open && self.is_whole_sum(value, env) {
            true => Fact::number(Num::Is("i64")),
            false => fact,
        }
    }

    /// Mark `name`, which `next` binds: it holds the whole number of a calculation, or an element of
    /// a list of floats that grows.
    pub(in super::super) fn note_whole_name(
        &self,
        next: &mut Env,
        name: &String,
        ann: Option<&TypeAnn>,
        (value, env): (&Node, &Env),
    ) {
        if ann.is_some() || self.contradicted.float_stores.contains(&site(name)) {
            return;
        }
        let whole = self.holds_whole_name(value, env) || self.is_whole_sum(value, env);
        let kind = if whole {
            WHOLE_MARK
        } else if self.reads_held(value, env) {
            HELD_MARK
        } else {
            return;
        };
        mark(next, name, kind);
    }

    /// The same for the name `var` of a row of `list`.
    pub(in super::super) fn note_held_row(
        &self,
        row: &mut Env,
        var: &String,
        list: &Node,
        env: &Env,
    ) {
        if self.holds_floats(list, env) {
            mark(row, var, HELD_MARK);
        }
    }

    /// Is `list` a list or a map of floats that grows?
    fn holds_floats(&self, list: &Node, env: &Env) -> bool {
        if self.is_without_floats(list, env) {
            return false;
        }
        match self.value_fact(list, env) {
            Fact::Elems(of, Aside(true)) | Fact::Map(of, _) => Of::fact(&of) == Some(Of::Float),
            _ => false,
        }
    }

    /// Is `list` a name, or a part of one, whose lists hold no float? No fact is copied for it.
    fn is_without_floats(&self, list: &Node, env: &Env) -> bool {
        match list {
            Node::Paren(inner, _) => self.is_without_floats(inner, env),
            Node::IndexAccess { receiver, .. } => self.is_without_floats(receiver, env),
            Node::Lit(Literal::Ident(name), span) => {
                let bound = self.local(name, *span, env);
                bound.is_some_and(|bound| without_floats(&bound.fact))
            }
            _ => false,
        }
    }

    /// Does `node` read a float out of a list or a map that grows, or is it the name of one?
    fn reads_held(&self, node: &Node, env: &Env) -> bool {
        let list = match node {
            Node::Paren(inner, _) => return self.reads_held(inner, env),
            Node::Lit(Literal::Ident(name), _) => return has_mark(HELD_MARK, name, env),
            Node::IndexAccess { receiver, .. } => receiver,
            Node::MethodCall {
                receiver, method, ..
            } if matches!(method.as_str(), "get" | "last" | "pop") => receiver,
            _ => return false,
        };
        self.holds_floats(list, env)
    }

    /// Does `node` hold the whole number of such a calculation, by its name or in one of its parts?
    pub(super) fn holds_whole_name(&self, node: &Node, env: &Env) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => has_mark(WHOLE_MARK, name, env),
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => {
                self.holds_whole_name(inner, env)
            }
            Node::Binary { left, right, .. } if is_calculation(node) => {
                self.holds_whole_name(left, env) || self.holds_whole_name(right, env)
            }
            _ => false,
        }
    }

    /// Is `node` a calculation of whole numbers with one out of a list of floats that grows? The
    /// reads are asked first: most programs have none, and the facts of all parts cost more.
    fn is_whole_sum(&self, node: &Node, env: &Env) -> bool {
        is_calculation(node)
            && self.has_held(node, env)
            && self.whole_numbers(node, env) == Some(true)
    }

    fn has_held(&self, node: &Node, env: &Env) -> bool {
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => self.has_held(inner, env),
            Node::Binary { left, right, .. } if is_calculation(node) => {
                self.has_held(left, env) || self.has_held(right, env)
            }
            _ => self.reads_held(node, env),
        }
    }

    /// Is a number of the calculation `node` read out of a list of floats that grows, and each other
    /// one an integer? `None`: it has another float, or a value that is no known number.
    fn whole_numbers(&self, node: &Node, env: &Env) -> Option<bool> {
        match node {
            Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => {
                self.whole_numbers(inner, env)
            }
            Node::Binary { left, right, .. } if is_calculation(node) => {
                let left = self.whole_numbers(left, env)?;
                Some(self.whole_numbers(right, env)? || left)
            }
            _ if self.reads_held(node, env) => Some(true),
            _ => match Of::fact(&self.value_fact(node, env))? {
                Of::Integer => Some(false),
                Of::Float | Of::Truth => None,
            },
        }
    }

    /// Does the name `name` of such a whole number get another float in `value`?
    pub(in super::super) fn is_float_store(&self, name: &str, value: &Node, env: &Env) -> bool {
        has_mark(WHOLE_MARK, name, env)
            && Of::fact(&self.value_fact(value, env)) == Some(Of::Float)
            && self.whole_numbers(value, env).is_none()
    }

    /// Judge the operator `node`: such a whole number beside another float is refused.
    pub(in super::super) fn whole_beside_float(&self, node: &Node, env: &Env) {
        let Node::Binary { left, right, .. } = node else {
            return;
        };
        if !env.contains_key(WHOLE_MARK) {
            return;
        }
        let float = |node: &Node| {
            Of::fact(&self.value_fact(node, env)) == Some(Of::Float)
                && self.whole_numbers(node, env).is_none()
        };
        for (side, other) in [(left, right), (right, left)] {
            if self.holds_whole_name(side, env) && float(other) {
                return self.misplace(Some((WHOLE.to_string(), false)), side.span());
            }
        }
    }

    /// The same for `value`, which stands where `declared` is declared, in no collection.
    pub(in super::super) fn whole_at_float(&self, declared: &Fact, value: &Node, env: &Env) {
        if Of::fact(declared) == Some(Of::Float) && self.holds_whole_name(value, env) {
            self.misplace(Some((WHOLE.to_string(), false)), value.span());
        }
    }
}
