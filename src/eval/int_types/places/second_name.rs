// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name of the type `[T; N]` that holds a list of its own (`fixed_copy`) is a value.
//!
//! Each read that hands the name on (`let c = b`, a part of a literal, a stored value, the value of
//! an arm) gives a copy, so no second name sees a later store. What only reads the name or changes
//! it in place is [`Typer::lend`]: an index, a method, an operator, a `for`, and an argument, which
//! lends a list to the function as each list does. A name that takes such a copy holds `[T; N]` too.

use super::super::cut_numbers::named;
use super::super::decls::Declared;
use super::super::two_arrays::bare;
use super::super::ty::{Ty, element};
use super::super::variants;
use super::super::{Engine, Typer};
use crate::ast::{Literal, MatchArm, Node, Pattern, TypeAnn};
use crate::eval::sum_methods::prelude_variant;

impl Typer<'_> {
    /// The code around `node` only reads it, or changes it in place: a name gives no copy there.
    pub(in super::super) fn lend(&mut self, node: &Node) {
        self.mixed.lent = named(node).map(|_| bare(node).span());
    }

    /// The type of a part that is read out of a value.
    pub(in super::super) fn part_of(&mut self, node: &mut Node, want: Option<&TypeAnn>) -> Ty {
        match node {
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let wanted = want.and_then(|want| variants::tuple_with(field, want));
                self.lend(receiver);
                let owner = self.at(receiver, wanted.as_ref());
                let ty = self.field(&owner, field);
                if let (Engine::Lowering, Ty::Is(tuple @ TypeAnn::Tuple { .. })) =
                    (self.engine, owner.or_i64())
                {
                    if ty != Ty::No {
                        self.cast(receiver, &tuple);
                    }
                }
                ty
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                let wanted = want.map(variants::list_of);
                self.lend(receiver);
                let of = self.at(receiver, wanted.as_ref());
                self.whole_count(index);
                self.expr(index);
                element(of)
            }
            Node::SliceRange {
                receiver,
                start,
                end,
                ..
            } => {
                self.expr(start);
                self.expr(end);
                self.lend(receiver);
                self.expr(receiver)
            }
            _ => Ty::No,
        }
    }

    /// The type `[T; N]` of `value` when each value that it gives is a copy of such a name.
    pub(in super::super) fn copied(&self, value: &mut Node) -> Option<TypeAnn> {
        let mut found: Option<TypeAnn> = None;
        let mut pending = vec![value];
        while let Some(end) = pending.pop() {
            match end {
                Node::Lit(_, span) => {
                    let written = self.mixed.copies.get(span)?;
                    if found.get_or_insert_with(|| written.clone()) != written {
                        return None;
                    }
                }
                // No value comes from here.
                Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } => {}
                end => {
                    let ends = Self::ends(end);
                    if ends.is_empty() {
                        return None;
                    }
                    pending.extend(ends);
                }
            }
        }
        found
    }

    /// The type `[T; N]` of the matched value `value`, when it is such a name (lent here) or a copy
    /// of one.
    pub(in super::super) fn lend_matched(&mut self, value: &Node) -> Option<TypeAnn> {
        self.lend(value);
        named(value).and_then(|name| self.bound(name)?.fixed.clone())
    }

    /// The name of a pattern that takes the whole matched value has its type `held`. Of a name that
    /// is lent to the `match` the arm starts with a copy: `b => body` is `b => { let b = b; body }`.
    pub(in super::super) fn fixed_arm(
        &mut self,
        arm: &mut MatchArm,
        matched: &mut Node,
        held: &Option<TypeAnn>,
    ) {
        let Pattern::Ident(name) = &arm.pattern else {
            return;
        };
        let fixed = held.clone().or_else(|| self.copied(matched));
        self.mark(name, |bound| bound.fixed = fixed);
        let (Some(held), false) = (held, self.engine == Engine::Updates) else {
            return;
        };
        let span = matched.span();
        let copy = Node::Let {
            name: name.clone(),
            mutable: true,
            ann: Some(held.clone()),
            value: Box::new(Node::Lit(Literal::Ident(name.clone()), span)),
            span,
        };
        let body = std::mem::replace(&mut arm.body, Node::Lit(Literal::Int(0), span));
        let stmts = match body {
            Node::Block { stmts, .. } => std::iter::once(copy).chain(stmts).collect(),
            body => vec![copy, body],
        };
        arm.body = Node::Block { stmts, span };
        self.changed = true;
    }

    /// The types of the arguments of a call of `callee`, which is `found`. An argument is lent,
    /// unless the call keeps it in a value, as `Some(x)` and `vec_push(v, x)` do.
    pub(in super::super) fn arguments(
        &mut self,
        (callee, found): (&str, Option<&Declared>),
        args: &mut [Node],
        wants: &[TypeAnn],
    ) -> Vec<Ty> {
        let of_std = |owner: Option<&str>| owner.is_some_and(|owner| owner.starts_with("std."));
        let makes = || prelude_variant(callee).is_some() || self.decls.payload(callee).is_some();
        let first_kept = match found {
            Some(found) if of_std(found.owner.as_deref()) => 1,
            None if makes() => 0,
            _ => args.len(),
        };
        let mut types = Vec::with_capacity(args.len());
        for (at, arg) in args.iter_mut().enumerate() {
            if at < first_kept {
                self.lend(arg);
            }
            let param = found.and_then(|found| found.params.get(at));
            if param.is_some_and(|param| Ty::of(param).int().is_some()) {
                self.whole_place(arg);
            } else {
                self.whole_typed(arg, param);
            }
            if first_kept == 0 && self.may_hold(arg) {
                let place = self.payload_of(callee, |_, part| part == at);
                self.whole_typed(arg, Some(&place.ann()));
            }
            types.push(self.at(arg, wants.get(at)));
        }
        types
    }
}
