// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The list literals that give the value of an `if` or a `match`: a list that grows, or an array
//! of the length that is written.

use super::ty::{HOLE, Ty};
use super::vec_element::grown;
use super::{Engine, Typer};
use crate::ast::{Literal, Node, TypeAnn};

impl Typer<'_> {
    /// The build of a list literal that gives the value of an `if` or a `match` beside a list:
    /// alone it is a value on the stack, which was then read as the handle of a list. Beside the
    /// name of a literal of constants, and where each end is a literal of constants of one
    /// length and no type is written, it stays such a value.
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
            let mut lengths = Vec::new();
            ends.iter_mut()
                .for_each(|end| self.lengths(end, &mut lengths));
            if lengths.first().is_some_and(Option::is_some)
                && lengths.windows(2).all(|two| two[0] == two[1])
            {
                return;
            }
        }
        let Some(of) = written.or(list) else {
            return;
        };
        if !ends.iter_mut().any(|end| self.names_fixed(end)) {
            ends.into_iter().for_each(|end| self.heap_list(end, &of));
        }
    }

    /// [`Self::heap_ends`] at a place that is written as a list that grows, `Vec<i64>` as the
    /// result, a parameter or a field: two literals of one length are lists there too.
    pub(super) fn heap_place(&mut self, value: &mut Node, place: &TypeAnn) {
        let branch = !Self::ends(value).is_empty();
        if self.engine != Engine::Lowering || !branch || self.names_fixed(value) {
            return;
        }
        if let Some(of) = grown(place) {
            self.heap_list(value, &of);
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
    /// a `let` gives it that type.
    pub(super) fn new_list(&mut self, place: &Ty, value: &mut Node) {
        let known = |args: &[TypeAnn]| !matches!(args, [TypeAnn::Named(of)] if of == HOLE);
        let list = match place.clone().or_i64() {
            Ty::Is(TypeAnn::Generic { name, args }) if name == "array" && known(&args) => {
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

    /// The length of each value that `end` can give, where it is a literal of constants.
    fn lengths(&self, end: &mut Node, all: &mut Vec<Option<usize>>) {
        if let Node::ArrayLit { elements, .. } = &*end {
            return all.push(self.fixed_value(end).then_some(elements.len()));
        }
        let ends = Self::ends(end);
        if ends.is_empty() {
            all.push(None);
        }
        ends.into_iter().for_each(|end| self.lengths(end, all));
    }

    fn names_fixed(&self, end: &mut Node) -> bool {
        match end {
            Node::Lit(..) => self.fixed_value(end),
            Node::ArrayLit { .. } => false,
            _ => Self::ends(end).into_iter().any(|end| self.names_fixed(end)),
        }
    }

    /// Write each list literal that gives `value` as a `let` of the list type `of` and its name.
    fn heap_list(&mut self, value: &mut Node, of: &TypeAnn) {
        let Node::ArrayLit { span, .. } = value else {
            let ends = Self::ends(value).into_iter();
            return ends.for_each(|end| self.heap_list(end, of));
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
