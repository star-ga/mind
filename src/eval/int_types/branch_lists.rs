// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The list literals that give the value of an `if` or a `match`: a list that grows, or an array
//! of the length that is written.

use super::bound::Bound;
use super::ty::{HOLE, Ty};
use super::vec_element::grown;
use super::{Engine, Typer};
use crate::ast::{Literal, Node, TypeAnn};
use crate::eval::struct_resolver::release_0108;

/// What a loop over a name stops at whose array a branch or a block gave, and the form that builds.
const GIVEN: &str = "loop over an array that an `if`, a `match` or a block gave to a name without a \
                     type (write its type where it is made, `let mut a: array<i64> = [1, 2];`)";

impl Typer<'_> {
    /// The build of a list literal that gives the value of an `if` or a `match` beside a list:
    /// alone it is a value on the stack, which was then read as the handle of a list. Where each end
    /// is a value on the stack of one length and no type is written, it stays such a value.
    pub(super) fn heap_ends<'n>(
        &mut self,
        want: Option<&TypeAnn>,
        list: Option<TypeAnn>,
        ends: impl Iterator<Item = &'n mut Node>,
    ) {
        if self.engine != Engine::Lowering || matches!(want, Some(TypeAnn::Array { .. })) {
            return;
        }
        let written = want.and_then(grown);
        let mut ends: Vec<&mut Node> = ends.collect();
        if written.is_none() {
            let mut lengths = ends.iter_mut().map(|end| self.literal_length(end));
            let first = lengths.next().flatten();
            if first.is_some() && lengths.all(|length| length == first) {
                return;
            }
        }
        let Some(of) = written.or(list) else {
            return;
        };
        ends.into_iter().for_each(|end| self.heap_list(end, &of));
    }

    /// [`Self::heap_ends`] at a place that is written as a list that grows, `Vec<i64>` as the
    /// result, a parameter or a field: two literals of one length are lists there too.
    pub(super) fn heap_place(&mut self, value: &mut Node, place: &TypeAnn) {
        let branch = !Self::ends(value).is_empty();
        if self.engine != Engine::Lowering || !branch {
            return;
        }
        if let Some(of) = grown(place) {
            self.heap_list(value, &of);
        }
    }

    /// Is one of the ends of the branch or the block `value` a name?
    fn ends_in_a_name(value: &mut Node) -> bool {
        let name = |end: &mut Node| {
            matches!(end, Node::Lit(Literal::Ident(_), _)) || Self::ends_in_a_name(end)
        };
        Self::ends(value).into_iter().any(name)
    }

    /// Can `value` stay on the stack in the name `place` of a literal of numbers? No type is written
    /// for it, and an assignment copies the literal that another name stands for.
    pub(super) fn may_keep_array(place: Option<&Bound>, value: &mut Node) -> bool {
        place.is_some_and(|bound| bound.literal.is_some()) && Self::ends_in_a_name(value)
    }

    /// The name `name` of a literal stands for `value` from here on, which can have another length: a
    /// copy of the name has that one. True: `value` is a branch or a block that stays on the stack.
    pub(super) fn new_length(
        &mut self,
        name: &str,
        at: &Bound,
        value: &mut Node,
        keeps: bool,
    ) -> bool {
        let length = at.literal.and_then(|_| self.literal_length(value));
        let given = keeps && length.is_some();
        self.mark(name, |bound| {
            (bound.given, bound.literal) = (given, length.or(bound.literal))
        });
        given
    }

    /// Refuse a loop over the name of a literal that got its value from a branch or a block: the build
    /// counts no rounds for it.
    pub(super) fn loop_over_given(&self, collection: &Node) {
        let Node::Lit(Literal::Ident(name), span) = collection else {
            return;
        };
        let given = self.bound(name).is_some_and(|bound| bound.given);
        if given && self.engine == Engine::Lowering {
            self.decls.refuse(*span, GIVEN);
        }
    }

    /// Is `value` a literal of constants or the name of one: a value of the length that is
    /// written, not a list that grows?
    pub(super) fn fixed_value(&self, value: &Node) -> bool {
        match value {
            Node::ArrayLit { elements, .. } => {
                let constant = |e: &Node| crate::opt::fold::const_int(e).is_some();
                !elements.is_empty() && elements.iter().all(constant)
            }
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|bound| {
                bound.open.is_some() && matches!(bound.ty, Ty::Is(TypeAnn::Generic { .. }))
            }),
            _ => false,
        }
    }

    /// `v = [1, 2]` for a list `v` that grows, and a store of one in a field: the literal is a new
    /// list too, not a value of the written length, so a second name of `v` is the same list. Only
    /// a `let` gives it that type. Release 0.10.8 refused the list, and so does a program in which
    /// it can take a record of another layout.
    pub(super) fn new_list(&mut self, place: &Ty, value: &mut Node) {
        let known = |args: &[TypeAnn]| !matches!(args, [TypeAnn::Named(of)] if of == HOLE);
        let list = match place.clone().or_i64() {
            Ty::Is(TypeAnn::Generic { name, args }) if name == "array" && known(&args) => {
                if release_0108::is_on() && !args.iter().all(release_0108::is_plain) {
                    return;
                }
                TypeAnn::Generic { name, args }
            }
            _ => return,
        };
        let number = |e: &Node| crate::opt::fold::const_int(e).is_some();
        let literal =
            matches!(value, Node::ArrayLit { elements, .. } if elements.iter().all(number));
        if self.engine != Engine::Lowering || !literal {
            return;
        }
        let span = value.span();
        let name = "__mind_new_list".to_string();
        let read = Node::Lit(Literal::Ident(name.clone()), span);
        let made = Node::Let {
            name,
            mutable: false,
            ann: Some(list),
            value: Box::new(std::mem::replace(value, Node::Lit(Literal::Int(0), span))),
            span,
        };
        *value = Node::Block {
            stmts: vec![made, read],
            span,
        };
        self.changed = true;
    }

    /// Write each list literal that gives `value` as a `let` of the list type `of` and its name, and
    /// each other value on the stack as a copy.
    fn heap_list(&mut self, value: &mut Node, of: &TypeAnn) {
        let Node::ArrayLit { span, .. } = value else {
            let ends = Self::ends(value);
            if !ends.is_empty() {
                return ends.into_iter().for_each(|end| self.heap_list(end, of));
            }
            if let Some(length) = self.literal_length(value) {
                self.list_of_fixed(value, of, length);
            }
            return;
        };
        let span = *span;
        self.fill(value, of);
        let literal = std::mem::replace(value, Node::Lit(Literal::Int(0), span));
        let name = format!("__arm_{}", span.start());
        let bound = Node::Let {
            name: name.clone(),
            mutable: false,
            ann: Some(of.clone()),
            value: Box::new(literal),
            span,
        };
        *value = Node::Block {
            stmts: vec![bound, Node::Lit(Literal::Ident(name), span)],
            span,
        };
        self.changed = true;
    }
}
