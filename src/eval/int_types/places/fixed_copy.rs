// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list that goes into a place of a fixed array `[T; N]`.
//!
//! A fixed array is a value (docs/ARRAY_SEMANTICS.md) and a list is a handle, so the place takes a
//! copy of the elements. A record in the list stays the same record. A list of another length stops
//! the program there, with the message below.
//!
//! An argument and a result have the form of the back end for `[T; N]`: `{ let l = v;
//! assert l.len() == N; let mut o: [T; N] = [0; N]; for i in 0..N { o[i] = l[i]; } o }`. A name
//! that a `let` binds to a list holds a list of its own, made by `o.push(l[i])`: each element type
//! and each method of a list works on it. `Bound::fixed` keeps the written type.

use super::super::cut_numbers::named;
use super::super::rebind::Read;
use super::super::two_arrays::{calculates, operands};
use super::super::ty::{HOLE, Ty, generic, is_float};
use super::super::{Engine, Typer};
use crate::ast::{BinOp, Literal, Node, Span, TypeAnn};
use crate::eval::type_names::FIXED_COPY;

/// The elements that one copy writes out as its first value.
const MOST: u32 = 1 << 20;

fn is_list(ty: &Ty) -> bool {
    list_of(ty, &TypeAnn::ScalarI64).is_some()
}

/// Is each value that `value` gives a literal of a list?
fn literals(value: &mut Node) -> bool {
    let literal = matches!(value, Node::ArrayLit { .. });
    let ends = Typer::ends(value);
    literal || !ends.is_empty() && ends.into_iter().all(literals)
}

/// The type of the list that `ty` is, also behind a borrow. `None`: it is no list, or a slice.
fn list_of(ty: &Ty, of: &TypeAnn) -> Option<TypeAnn> {
    let Ty::Is(mut list) = ty.clone().or_i64() else {
        return None;
    };
    while let TypeAnn::Ref { target, .. } = list {
        list = *target;
    }
    match &mut list {
        TypeAnn::Generic { name, args } if matches!(name.as_str(), "array" | "Vec") => {
            if matches!(&args[..], [TypeAnn::Named(part)] if part == HOLE) {
                args[0] = of.clone();
            }
            Some(list)
        }
        TypeAnn::Named(name) if name == "Vec" => Some(list),
        _ => None,
    }
}

impl Typer<'_> {
    /// The type of a literal or a name. The name of a literal of constants or of a fixed array is no
    /// list: keep that, for a name of a block is not known behind the block. A name that holds a
    /// list for a fixed array gives a copy, unless it is lent or its reader is no code (`kept`).
    pub(in super::super) fn read(&mut self, node: &mut Node, kept: Read) -> Ty {
        let Node::Lit(literal, span) = &*node else {
            return Ty::No;
        };
        let lent = self.mixed.lent.take() == Some(*span) || kept != Read::Value;
        let ty = self.literal(literal, *span);
        let literal = matches!(ty, Ty::Is(TypeAnn::Generic { .. })) && self.fixed_value(node);
        let length = self.literal_of(node);
        if literal || length.is_some() || matches!(ty, Ty::Is(TypeAnn::Array { .. })) {
            self.mixed.fixed.insert(*span, length);
        } else {
            self.mixed.fixed.remove(span);
        }
        let span = *span;
        self.mixed.copies.remove(&span);
        let written = named(node).and_then(|name| self.bound(name)?.fixed.clone());
        let (Some(written), false, false) = (written, lent, self.engine == Engine::Updates) else {
            return ty;
        };
        let (TypeAnn::Array { length, .. }, Ty::Is(own)) = (&written, &ty) else {
            return ty;
        };
        *node = self.copy_of(node, own.clone(), (own, Vec::new()), *length);
        self.changed = true;
        // `copied` finds it by the name that the copy ends in.
        let end = Self::ends(node).last().map_or(span, |name| name.span());
        self.mixed.copies.insert(end, written);
        ty
    }

    /// [`Self::fill`] for the whole value of an argument, a result or a name.
    pub(in super::super) fn fill_place(&mut self, value: &mut Node, ty: &Ty, place: &TypeAnn) {
        self.fill(value, place);
        let Some((list, of, length)) = self.list_at(value, ty, place) else {
            return self.same_literal(value, place);
        };
        if length > MOST {
            let what = "copy of a list into a fixed array of more than 1048576 elements";
            return self.decls.refuse(value.span(), what);
        }
        let zero = match is_float(&self.decls.resolve(&of)) {
            true => Literal::Float(0.0),
            false => Literal::Int(0),
        };
        let first = vec![Node::Lit(zero, value.span()); length as usize];
        *value = self.copy_of(value, list, (place, first), length);
    }

    /// [`Self::fill`] for the value of a new name that is written with the type `place`: the type
    /// of its own list, when the value is a list and `place` a fixed array.
    pub(in super::super) fn fill_name(
        &mut self,
        value: &mut Node,
        ty: &Ty,
        place: &TypeAnn,
    ) -> Option<TypeAnn> {
        if self.copied(value).as_ref() == Some(place) {
            return Some(ty.clone().ann());
        }
        self.fill(value, place);
        let Some((list, of, length)) = self.list_at(value, ty, place) else {
            self.same_literal(value, place);
            return None;
        };
        let own = generic("array", vec![of]).ann();
        *value = self.copy_of(value, list, (&own, Vec::new()), length);
        Some(own)
    }

    /// The same for a later value of a name that holds the list `own` for the type `place`.
    pub(in super::super) fn fill_again(
        &mut self,
        value: &mut Node,
        ty: &Ty,
        (place, own): (&TypeAnn, &TypeAnn),
    ) {
        // A value of numbers that a name stands for, or a fixed array, is no list yet.
        let from = match (self.literal_of(value), place, ty) {
            (Some(length), TypeAnn::Array { element, .. }, _) => Some(TypeAnn::Array {
                element: element.clone(),
                length: u32::try_from(length).unwrap_or(u32::MAX),
            }),
            (_, _, Ty::Is(from @ TypeAnn::Array { .. })) => Some(from.clone()),
            _ => None,
        };
        let one = Self::ends(value).is_empty();
        if self.engine == Engine::Updates || self.fill_name(value, ty, place).is_some() {
            return;
        }
        match (from, place) {
            (Some(from), TypeAnn::Array { length, .. }) if one => {
                *value = self.copy_of(value, from, (own, Vec::new()), *length);
                self.changed = true;
            }
            _ if literals(value) => self.fill(value, own),
            // Nobody knows the type: the value stays as it is written.
            _ if one && *ty == Ty::No => {}
            _ => {
                let what = "value of a fixed array from two ways: give each way its own assignment";
                self.decls.refuse(value.span(), what);
            }
        }
    }

    /// The length of the value on the stack that a new name of `value` stands for: a literal of
    /// numbers, a name of one, an `if` or a `match` with such a value of one length on each way (the
    /// build keeps it so, `heap_ends`), and an operator on two of them, which works by elements.
    pub(in super::super) fn literal_length(&self, value: &mut Node) -> Option<usize> {
        let parts = match value {
            Node::Lit(_, span) => return self.mixed.fixed.get(span).copied().flatten(),
            Node::ArrayLit { .. } => {
                return self.fixed_value(value).then(|| self.table(value)).flatten();
            }
            value if calculates(value) => operands(value)?.into(),
            value => Self::ends(value),
        };
        let mut lengths = parts.into_iter().map(|part| self.literal_length(part));
        let first = lengths.next()??;
        lengths.all(|length| length == Some(first)).then_some(first)
    }

    /// Write `value`, `length` numbers on the stack, as a new list of the type `own`.
    pub(in super::super) fn list_of_fixed(
        &mut self,
        value: &mut Node,
        own: &TypeAnn,
        length: usize,
    ) {
        let of = match own {
            TypeAnn::Generic { args, .. } if !matches!(&args[..], [TypeAnn::Named(part)] if part == HOLE) => {
                args[0].clone()
            }
            _ => TypeAnn::ScalarI64,
        };
        let length = u32::try_from(length).unwrap_or(u32::MAX);
        let element = Box::new(of);
        let from = TypeAnn::Array { element, length };
        *value = self.copy_of(value, from, (own, Vec::new()), length);
        self.changed = true;
    }

    /// The length of the literal of numbers that a name `value` stands for.
    fn literal_of(&self, value: &Node) -> Option<usize> {
        match value {
            Node::Paren(inner, _) => self.literal_of(inner),
            Node::Lit(Literal::Ident(name), _) => match self.bound(name) {
                Some(bound) => bound.literal,
                None => self.decls.literal(name),
            },
            _ => None,
        }
    }

    /// Such a literal of another length than the fixed array `place` stops the program there.
    fn same_literal(&mut self, value: &mut Node, place: &TypeAnn) {
        let (Some(found), TypeAnn::Array { length, .. }) = (self.literal_of(value), place) else {
            return;
        };
        if self.engine == Engine::Updates || u32::try_from(found) == Ok(*length) {
            return;
        }
        let span = value.span();
        let number = |n: i64| Node::Lit(Literal::Int(n), span);
        let stop = same_length(
            number(found as i64),
            number((*length).into()),
            *length,
            span,
        );
        let taken = std::mem::replace(value, number(0));
        let stmts = vec![stop, taken];
        *value = Node::Block { stmts, span };
        self.changed = true;
    }

    /// `value`, of the type `ty`, at a place of the type `place`: the type of the list that it is,
    /// and the element type and the length of the fixed array that `place` is.
    fn list_at(
        &mut self,
        value: &mut Node,
        ty: &Ty,
        place: &TypeAnn,
    ) -> Option<(TypeAnn, TypeAnn, u32)> {
        let TypeAnn::Array {
            element: of,
            length,
        } = place
        else {
            return None;
        };
        let list = list_of(ty, of)?;
        if self.engine == Engine::Updates || !self.gives_list(value) {
            return None;
        }
        // A literal in a branch beside the list is a list too.
        self.fill(value, &list);
        self.changed = true;
        Some((list, (**of).clone(), *length))
    }

    /// Is each value that `value` gives a list or a literal, and one of them a list?
    fn gives_list(&mut self, value: &mut Node) -> bool {
        let one = Self::ends(value).is_empty();
        let mut pending = vec![value];
        let mut found = false;
        while let Some(end) = pending.pop() {
            match end {
                Node::Lit(_, span) if self.mixed.fixed.contains_key(span) => return false,
                Node::ArrayLit { .. } => continue,
                _ => {}
            }
            if calculates(end) && self.literal_length(end).is_some() {
                return false;
            }
            if Self::ends(end).is_empty() {
                let known = one || matches!(end, Node::Lit(..));
                if !known && !is_list(&self.expr(&mut end.clone())) {
                    return false;
                }
                found = true;
            }
            pending.extend(Self::ends(end));
        }
        found
    }

    /// The copy of the list `value` into a new `out` of the type and the first value of `place`.
    fn copy_of(
        &mut self,
        value: &mut Node,
        list: TypeAnn,
        (place, first): (&TypeAnn, Vec<Node>),
        length: u32,
    ) -> Node {
        let grows = !matches!(place, TypeAnn::Array { .. });
        let fixed = matches!(list, TypeAnn::Array { .. });
        let span = value.span();
        self.mixed.names += 1;
        let number = self.mixed.names;
        let [from, out, at] =
            ["from", "out", "at"].map(|part| format!("{FIXED_COPY}{number}_{part}"));
        let int = |n: u32| Node::Lit(Literal::Int(i64::from(n)), span);
        // The test run finds the constant of another module by the place of its name: the names
        // here have none of their own, so the place of `lib.K` is not theirs.
        let own = match self.engine {
            Engine::Evaluator => Span::new(span.start(), span.start()),
            _ => span,
        };
        let read = |name: &str| Node::Lit(Literal::Ident(name.to_string()), own);
        let part = |name: &str| (Box::new(read(name)), Box::new(read(&at)));
        let bind = |name: &str, mutable: bool, ty: &TypeAnn, value: Node| Node::Let {
            name: name.to_string(),
            mutable,
            ann: Some(ty.clone()),
            value: Box::new(value),
            span,
        };
        let first = Node::ArrayLit {
            elements: first,
            span,
        };
        let mark = self.order.len();
        let taken = std::mem::replace(value, int(0));
        let mut whole = vec![bind(&from, false, &list, taken)];
        self.bind(&from, Ty::Is(list), true);
        whole.push(bind(&out, true, place, first));
        self.bind(&out, Ty::Is(place.clone()), true);
        let (receiver, index) = part(&from);
        let taken = Node::IndexAccess {
            receiver,
            index,
            span,
        };
        let (receiver, index) = part(&out);
        let store = match grows {
            true => Node::MethodCall {
                receiver,
                method: "push".to_string(),
                args: vec![taken],
                span,
            },
            false => Node::IndexAssign {
                receiver,
                index,
                value: Box::new(taken),
                span,
            },
        };
        let turns = Node::For {
            var: at.clone(),
            start: Box::new(int(0)),
            end: Box::new(int(length)),
            inclusive: false,
            body: vec![store],
            attrs: Vec::new(),
            span,
        };
        let stop =
            (!fixed).then(|| same_length(length_of(read(&from), span), int(length), length, span));
        let mut rest: Vec<Node> = stop.into_iter().chain([turns]).collect();
        for stmt in &mut rest {
            self.expr(stmt);
        }
        self.close(mark);
        whole.extend(rest);
        whole.push(read(&out));
        Node::Block { stmts: whole, span }
    }
}

/// The length of `list`.
fn length_of(list: Node, span: Span) -> Node {
    Node::MethodCall {
        receiver: Box::new(list),
        method: "len".to_string(),
        args: Vec::new(),
        span,
    }
}

/// The stop for a list of another length than `length`.
fn same_length(found: Node, wanted: Node, length: u32, span: Span) -> Node {
    Node::Assert {
        cond: Box::new(Node::Binary {
            op: BinOp::Eq,
            left: Box::new(found),
            right: Box::new(wanted),
            span,
        }),
        msg: Some(format!(
            "a list with another length than {length} goes into a fixed array of {length}"
        )),
        span,
    }
}
