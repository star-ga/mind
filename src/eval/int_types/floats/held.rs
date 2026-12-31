// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list or a map of floats that grows keeps whole numbers only: no build stores a float in it.
//! What is read out of it is an integer, so `a[0] / a[1]` of 7 and 2 was 3. A read beside an
//! operator, at a float place and at a name gets the type that the list declares written there.

//!
//! A place of a whole number takes the whole numbers themselves: a `print`, a name or a field of an
//! integer type and an element of such a list. A calculation there is one of integers, as before.

use std::collections::HashSet;

use super::super::bound::Bound;
use super::super::float_payload::{Key, key};
use super::super::ty::{Int, Ty, above_i64, element, int_of, is_float, parts_of_ref};
use super::super::variants::{self, target};
use super::super::{Engine, Typer};
use super::whole_as_float;
use crate::ast::{BinOp, Literal, Node, Pattern, Span, TypeAnn};
use crate::opt::fold::const_int;

#[derive(Default)]
pub(in super::super) struct State {
    /// The reads of such a list, and the whole numbers beside them, that became a float.
    casts: HashSet<Key>,
    /// The names and the reads that a place of a whole number is calculated of.
    whole: HashSet<Key>,
    /// The `let`s without a type that hold the whole number of a calculation, and the ones of them
    /// that also get another float: these hold the float.
    named: HashSet<Span>,
    floats: HashSet<Span>,
    /// The names that also get another float than one of whole numbers.
    others: HashSet<String>,
}

fn calculates(op: BinOp) -> bool {
    use BinOp::{Add, Div, Mod, Mul, Sub};
    matches!(op, Add | Sub | Mul | Div | Mod)
}

fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => bare(inner),
        node => node,
    }
}

/// The values that `node` can have, one for each way through it; `None`: it has one way. No list is
/// made of them: most values are asked in vain.
fn ways(node: &Node) -> Option<impl Iterator<Item = &Node>> {
    let (ends, arms) = match node {
        Node::Paren(inner, _) => ([Some(&**inner), None], &[][..]),
        Node::Block { stmts, .. } => ([stmts.last(), None], &[][..]),
        Node::If {
            then_branch,
            else_branch: Some(other),
            ..
        } => ([then_branch.last(), other.last()], &[][..]),
        Node::Match { arms, .. } => ([None, None], &arms[..]),
        _ => return None,
    };
    let arms = arms.iter().map(|arm| &arm.body);
    Some(ends.into_iter().flatten().chain(arms))
}

/// The values at the ends of all ways through `node`.
fn every_way(node: &mut Node) -> Vec<&mut Node> {
    let split = ways(node).is_some();
    match split {
        true => Typer::ends(node).into_iter().flat_map(every_way).collect(),
        false => vec![node],
    }
}

/// Note each name that the value of `node` is calculated of, and each read `below` an operator: one
/// that is the value itself is a whole number as it is.
fn leaves(node: &Node, below: bool, all: &mut HashSet<Key>) {
    match node {
        Node::Neg { operand, .. } => leaves(operand, true, all),
        Node::Binary {
            op, left, right, ..
        } if calculates(*op) => {
            leaves(left, true, all);
            leaves(right, true, all);
        }
        _ => match ways(node) {
            Some(ways) => ways.for_each(|way| leaves(way, below, all)),
            None => {
                if matches!(node, Node::Lit(Literal::Ident(_), _)) || below && read(node).is_some()
                {
                    all.insert(key(node));
                }
            }
        },
    }
}

/// The collection that `node` reads one value of.
fn read(node: &Node) -> Option<&Node> {
    match node {
        Node::Paren(inner, _) => read(inner),
        Node::IndexAccess { receiver, .. } => Some(receiver),
        Node::MethodCall {
            receiver, method, ..
        } if matches!(method.as_str(), "get" | "last" | "pop") => Some(receiver),
        _ => None,
    }
}

/// The numbers that `node` is calculated of, on each way through it.
fn numbers<'a>(node: &'a Node, all: &mut Vec<&'a Node>) {
    match node {
        Node::Neg { operand, .. } => numbers(operand, all),
        Node::Binary {
            op, left, right, ..
        } if calculates(*op) => {
            numbers(left, all);
            numbers(right, all);
        }
        _ => match ways(node) {
            Some(ways) => ways.for_each(|way| numbers(way, all)),
            None => all.push(node),
        },
    }
}

/// Is `node` a calculation, on each way through it?
fn calculated(node: &Node) -> bool {
    match node {
        Node::Neg { .. } => true,
        Node::Binary { op, .. } => calculates(*op),
        _ => ways(node)
            .is_some_and(|mut ways| ways.next().is_some_and(calculated) && ways.all(calculated)),
    }
}

/// Can a way through `node` bind a name in front of its value, by a statement or by a pattern?
fn binds(node: &Node) -> bool {
    match node {
        Node::Block { stmts, .. } => stmts.len() > 1,
        Node::If {
            then_branch,
            else_branch,
            ..
        } => then_branch.len() > 1 || else_branch.as_ref().is_some_and(|other| other.len() > 1),
        Node::Match { arms, .. } => {
            (arms.iter()).any(|arm| !matches!(arm.pattern, Pattern::Literal(_) | Pattern::Wildcard))
        }
        _ => false,
    }
}

/// Is no float in `ty`, a list or a map as it is written? A name of a type is not looked up.
fn no_float(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Generic { name, args } => {
            matches!(name.as_str(), "array" | "map" | "Vec") && args.iter().all(no_float)
        }
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => no_float(element),
        ty => *ty == TypeAnn::ScalarBool || int_of(ty).is_some(),
    }
}

impl Typer<'_> {
    /// Can a number that `value` is made of be a float out of a list that grows? This is asked
    /// before all else and makes nothing: most programs have no such list.
    pub(in super::super) fn may_hold(&self, value: &Node) -> bool {
        self.may_be_held(value, false)
    }

    /// `inside`: `node` stands behind what [`binds`] names.
    fn may_be_held(&self, node: &Node, inside: bool) -> bool {
        match node {
            Node::Neg { operand, .. } => self.may_be_held(operand, inside),
            Node::Binary {
                op, left, right, ..
            } if calculates(*op) => {
                self.may_be_held(left, inside) || self.may_be_held(right, inside)
            }
            Node::Tuple { elements, .. } | Node::ArrayLit { elements, .. } => {
                elements.iter().any(|part| self.may_be_held(part, inside))
            }
            Node::Lit(Literal::Ident(name), _) => {
                inside || self.bound(name).is_some_and(|bound| bound.held)
            }
            _ => match (ways(node), read(node)) {
                (Some(mut ways), _) => {
                    let inside = inside || binds(node);
                    ways.any(|way| self.may_be_held(way, inside))
                }
                (None, Some(list)) => inside || !self.is_without_floats(list),
                (None, None) => false,
            },
        }
    }

    /// Is `list` a name, or a part of one, whose written type has no float?
    fn is_without_floats(&self, list: &Node) -> bool {
        match bare(list) {
            Node::Lit(Literal::Ident(name), _) => self
                .bound(name)
                .is_some_and(|bound| matches!(&bound.ty, Ty::Is(ty) if no_float(ty))),
            part => read(part).is_some_and(|list| self.is_without_floats(list)),
        }
    }

    /// Is `part` a float out of a list that grows, by its read or by its name?
    fn is_held(&mut self, part: &Node) -> bool {
        match bare(part) {
            Node::Lit(Literal::Ident(name), _) => self.bound(name).is_some_and(|b| b.held),
            part => self.held_type(part).is_some(),
        }
    }

    /// Has the calculation `node` whole numbers only, and is one of them read out of a list of floats
    /// that grows? The reads are asked first, for only they answer without typing a part again.
    fn whole_numbers(&mut self, node: &Node) -> bool {
        let mut parts = Vec::new();
        numbers(node, &mut parts);
        let mut others = Vec::new();
        for part in &parts {
            if !self.is_held(part) {
                others.push(*part);
            }
        }
        others.len() < parts.len()
            && others.into_iter().all(|part| {
                let ty = self.expr(&mut part.clone());
                ty.int().is_some() || ty == Ty::Lit
            })
    }

    /// Is `list` a name whose list has no written type? Its literal is an array that holds floats.
    fn is_open_list(&self, list: &Node) -> bool {
        matches!(list, Node::Lit(Literal::Ident(name), _)
            if self.bound(name).is_none_or(|bound| bound.open.is_some()))
            || matches!(list, Node::ArrayLit { .. } | Node::MapLit { .. })
    }

    /// The type of the float that `node` reads out of a collection that grows.
    fn held_type(&mut self, node: &Node) -> Option<TypeAnn> {
        if self.engine == Engine::Updates {
            return None;
        }
        let list = read(node).filter(|list| !self.is_open_list(list))?;
        let of = parts_of_ref(self.expr(&mut list.clone()));
        let grows = matches!(&of, Ty::Is(TypeAnn::Generic { name, .. })
            if matches!(name.as_str(), "array" | "map"));
        match element(of) {
            Ty::Is(float) if grows && is_float(&float) => Some(float),
            _ => None,
        }
    }

    /// Write the type of `node` when it reads a float out of a collection that grows.
    pub(in super::super) fn held_float(&mut self, node: &mut Node) {
        if self.float.held.whole.contains(&key(bare(node))) {
            return;
        }
        if let Some(float) = self.held_type(node) {
            self.held_cast(node, &float);
        }
    }

    fn held_cast(&mut self, node: &mut Node, float: &TypeAnn) {
        self.cast(node, float);
        self.float.held.casts.insert(key(node));
    }

    /// The type of `node` when it is a float that is calculated of the whole numbers of such a
    /// list, and of no other float.
    fn held_as(&self, node: &Node) -> Option<TypeAnn> {
        match node {
            Node::As { expr, ty, span } if is_float(ty) => {
                let written = *span == expr.span() && self.held_as(expr).is_some();
                (written || self.float.held.casts.contains(&key(node))).then(|| ty.clone())
            }
            Node::Lit(Literal::Ident(name), _) => match self.bound(name)? {
                Bound {
                    held: true,
                    ty: Ty::Is(ty),
                    ..
                } => Some(ty.clone()),
                _ => None,
            },
            Node::Neg { operand, .. } => self.held_as(operand),
            // `-x`, as `float_neg` writes it.
            Node::Binary {
                op: BinOp::Sub,
                left,
                right,
                span,
            } if left.span() == *span => self.held_as(right),
            Node::Binary {
                op, left, right, ..
            } if calculates(*op) => self.held_as(left).filter(|_| self.held_as(right).is_some()),
            _ => {
                let mut types = ways(node)?.map(|way| self.held_as(way));
                let first = types.next()??;
                types.all(|ty| ty.is_some()).then_some(first)
            }
        }
    }

    /// Does the new name `name` of `value` hold such a float, also after each assignment?
    pub(in super::super) fn held_name(&self, name: &str, value: &Node) -> bool {
        self.held_as(value).is_some() && !self.float.held.others.contains(name)
    }

    /// `value`, typed just now, goes into `name`. One that is another float has no whole number to
    /// print: type the body again without the mark.
    pub(in super::super) fn held_written(
        &mut self,
        name: &str,
        target: &Bound,
        (value, ty): (&Node, &Ty),
    ) {
        let float = matches!(ty, Ty::Is(ty) if is_float(ty));
        let own = target.from.map(|(own, _)| own);
        let named = own.filter(|own| float && self.float.held.named.contains(own));
        if (target.held || named.is_some()) && const_int(value).is_none() {
            let whole = self.held_as(value).is_some() || self.held_type(value).is_some();
            let new = !whole
                && match named {
                    Some(own) => self.float.held.floats.insert(own),
                    None => self.float.held.others.insert(name.to_string()),
                };
            self.again |= new;
        }
    }

    /// `value` goes into a place of a whole number.
    pub(in super::super) fn whole_place(&mut self, value: &Node) {
        if self.may_hold(value) {
            leaves(value, false, &mut self.float.held.whole);
        }
    }

    /// [`Self::whole_place`] for an index or an end of a range, when it reads such a list.
    pub(in super::super) fn whole_count(&mut self, value: &Node) {
        if calculated(value) && self.may_hold(value) && self.whole_numbers(value) {
            self.whole_place(value);
        }
    }

    /// The same for the value of a cast to an integer, when a whole number stands in it: elements of
    /// the list alone are calculated as floats there, `(a[0] / a[1] * a[1]) as i64`.
    pub(in super::super) fn whole_cast(&mut self, value: &Node) {
        if !self.may_hold(value) {
            return;
        }
        let mut parts = Vec::new();
        numbers(value, &mut parts);
        if parts.into_iter().any(|part| !self.is_held(part)) {
            self.whole_count(value);
        }
    }

    /// [`Self::whole_place`] for each part of `value` whose place in `place`, a written type, is an
    /// integer or a `bool`: the value itself, or a part of a tuple or of a list.
    pub(in super::super) fn whole_typed(&mut self, value: &Node, place: Option<&TypeAnn>) {
        if self.may_hold(value) {
            self.whole_parts(value, place);
        }
    }

    fn whole_parts(&mut self, value: &Node, place: Option<&TypeAnn>) {
        let Some(place) = place.map(target) else {
            return;
        };
        if int_of(place).is_some() || *place == TypeAnn::ScalarBool {
            return self.whole_place(value);
        }
        match value {
            Node::Tuple { elements, .. } => {
                for (at, part) in elements.iter().enumerate() {
                    self.whole_parts(part, variants::part(Some(place), at));
                }
            }
            Node::ArrayLit { elements, .. } => {
                let part = variants::element_of(place);
                (elements.iter()).for_each(|value| self.whole_parts(value, part.as_ref()));
            }
            _ => {
                let ways = ways(value).into_iter().flatten();
                ways.for_each(|way| self.whole_parts(way, Some(place)));
            }
        }
    }

    /// [`Self::whole_typed`] for the result of the function.
    pub(in super::super) fn whole_result(&mut self, value: &Node) {
        let place = self.result.take();
        self.whole_typed(value, place.as_ref());
        self.result = place;
    }

    /// `value` goes into the collection `list`: no build stores a float in one that grows.
    pub(in super::super) fn whole_part(&mut self, value: &Node, list: &Ty) {
        if !self.may_hold(value) {
            return;
        }
        let grows = matches!(list, Ty::Is(TypeAnn::Generic { name, .. }) if name == "array");
        match element(list.clone()) {
            Ty::Is(of) if is_float(&of) => {
                if grows {
                    self.whole_place(value);
                }
            }
            of => self.whole_typed(value, Some(&of.ann())),
        }
    }

    /// Is `node`, which is typed now, a number of such a place?
    pub(in super::super) fn whole_leaf(&mut self, node: &Node) -> bool {
        let whole = &mut self.float.held.whole;
        // A cast stands at the place of its value, which is no number of the place then.
        !whole.is_empty()
            && !matches!(node, Node::Paren(..))
            && whole.remove(&key(node))
            && !matches!(node, Node::As { .. })
    }

    /// `node`, typed just now: a number of a place of a whole number (`whole`) is that number, and
    /// where one way of a value gives such a float, each other one gives a float too.
    pub(in super::super) fn held_value(&mut self, node: &mut Node, whole: bool) -> Option<Ty> {
        if whole && (self.held_as(node).is_some() || self.held_type(node).is_some()) {
            self.cast(node, &TypeAnn::ScalarI64);
            return Some(Ty::Is(TypeAnn::ScalarI64));
        }
        let branch = matches!(node, Node::If { .. } | Node::Match { .. });
        if self.float.held.casts.is_empty() || !branch {
            return None;
        }
        let float = every_way(node).iter().find_map(|end| self.held_as(end))?;
        self.even_ways(node, &float);
        Some(Ty::Is(float))
    }

    /// Each way of `node` gives a float: one that reads a whole number gives it as `float`.
    fn even_ways(&mut self, node: &mut Node, float: &TypeAnn) {
        for end in every_way(node) {
            if self.held_as(end).is_some() {
                continue;
            }
            let name = matches!(end, Node::Lit(Literal::Ident(name), _)
                if self.bound(name).is_some_and(|bound| bound.ty.int().is_some()));
            match name || const_int(end).is_some() {
                true => self.held_cast(end, float),
                false => self.held_float(end),
            }
        }
    }

    /// `value` goes into a place of a float: a number of such a list goes in as the float, on each
    /// way that gives one.
    pub(in super::super) fn held_place(&mut self, value: &mut Node) {
        if ways(value).is_none() {
            return self.held_float(value);
        }
        let ends: Vec<Node> = every_way(value).iter().map(|end| (**end).clone()).collect();
        if let Some(float) = ends.iter().find_map(|end| self.held_type(end)) {
            self.even_ways(value, &float);
        }
    }

    /// A whole number beside such a float is that float: no back end calculates with both.
    pub(in super::super) fn whole_beside(
        &mut self,
        op: BinOp,
        (left, l): (&mut Node, &mut Ty),
        (right, r): (&mut Node, &mut Ty),
    ) {
        let number = |ty: &Ty| *ty == Ty::Lit || ty.int().is_some();
        let (side, own, float) = match (self.held_as(left), self.held_as(right)) {
            (Some(float), None) if number(r) => (right, r, float),
            (None, Some(float)) if number(l) => (left, l, float),
            _ => return,
        };
        // The build compares a constant with a float itself.
        if !calculates(op) && const_int(side).is_some() {
            return;
        }
        if own.int() == Some(Int::U64) {
            self.show_unsigned(side);
        }
        self.held_cast(side, &float);
        *own = Ty::Is(float);
    }

    /// `part` of a literal with floats: a whole number, also a calculated one, is written as the
    /// float.
    pub(in super::super) fn part_as_float(&mut self, part: &mut Node) {
        if whole_as_float(part) {
            self.changed = true;
        } else if let Some(number) = const_int(part).filter(|_| !above_i64(part)) {
            *part = Node::Lit(Literal::Float(number as f64), part.span());
            self.changed = true;
        }
    }

    /// The `let` in `node`: a name without a written type has the type of the float too.
    pub(in super::super) fn held_let(&mut self, node: &mut Node) -> Ty {
        if let Node::Let {
            ann: None,
            value,
            span,
            ..
        } = node
        {
            // Its value was the whole number of the calculation in each program that 0.10.8 built.
            let float = self.float.held.floats.contains(span);
            let open = !float && calculated(value) && self.may_hold(value);
            if open && self.whole_numbers(value) {
                self.whole_place(value);
                self.float.held.named.insert(*span);
            } else {
                self.held_float(value);
            }
        }
        self.hold_word(node);
        self.let_stmt(node)
    }

    /// [`Self::held_float`] for both operands of `node`.
    pub(in super::super) fn held_beside(&mut self, node: &mut Node) {
        if let Node::Binary { left, right, .. } = node {
            self.held_float(left);
            self.held_float(right);
        }
    }

    /// The body of a loop over a collection that grows starts with its name as the float.
    pub(in super::super) fn held_row(
        &mut self,
        var: &str,
        (list, of): (&Node, &Ty),
        body: &mut Vec<Node>,
    ) {
        let grows = matches!(of, Ty::Is(TypeAnn::Generic { name, .. }) if name == "array");
        let Ty::Is(float) = element(of.clone()) else {
            return;
        };
        let span = body.first().map(Node::span);
        let (true, true, Some(span)) = (grows, is_float(&float), span) else {
            return;
        };
        if self.engine == Engine::Updates || self.is_open_list(list) {
            return;
        }
        let mut value = Node::Lit(Literal::Ident(var.to_string()), span);
        self.held_cast(&mut value, &float);
        let row = Node::Let {
            name: var.to_string(),
            mutable: false,
            ann: Some(float),
            value: Box::new(value),
            span,
        };
        body.insert(0, row);
    }
}
