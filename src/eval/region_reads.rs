// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the text of one function says of the arrays that a `region` stores in: can any code read
//! the stored value? Each name is followed to its binding. The answer is "no" only where the text
//! shows it; [`Text::keeps`] has the list. A position is an offset in the source.

use crate::ast::{Literal, Node, Param, Pattern, TypeAnn};
use crate::eval::closures::node_children_ref;

type Extent = (usize, usize);

/// From the start of the first statement to the end of the last one.
fn extent(stmts: &[Node]) -> Extent {
    let start = stmts.first().map_or(0, |stmt| stmt.span().start());
    (start, stmts.last().map_or(0, |stmt| stmt.span().end()))
}

fn find(scope: &[(&str, usize)], name: &str) -> Option<usize> {
    scope.iter().rev().find(|(n, _)| *n == name).map(|b| b.1)
}

/// Is `stmt` a write of the whole variable `name`?
fn writes(stmt: &Node, name: &str) -> bool {
    matches!(stmt, Node::Assign { name: own, .. } if own == name)
}

/// The index, when it is a written integer.
fn element(index: &Node) -> Option<i64> {
    match index {
        Node::Lit(Literal::Int(value), _) => Some(*value),
        _ => None,
    }
}

struct Binding {
    /// Where it is bound; a parameter at 0.
    place: usize,
    /// Is it a `let`, or a parameter by value? No other binding holds an array of its own.
    own: bool,
}

/// One read of a variable, or one store in an element of it.
struct Mention {
    binding: usize,
    place: usize,
    element: Option<i64>,
}

pub(super) struct Region<'a> {
    pub(super) node: &'a Node,
    /// The names in scope where it starts.
    scope: Vec<(&'a str, usize)>,
    /// The loops around it, the outermost one first, each with its body.
    loops: Vec<(usize, &'a [Node])>,
    /// The other branches of each `if`, and the other arms of each `match`, around it.
    excluded: Vec<Extent>,
}

#[derive(Default)]
pub(super) struct Text<'a> {
    scope: Vec<(&'a str, usize)>,
    bindings: Vec<Binding>,
    reads: Vec<Mention>,
    stores: Vec<Mention>,
    /// The bindings that a borrow or a closure takes.
    taken: Vec<usize>,
    loops: Vec<(usize, &'a [Node])>,
    excluded: Vec<Extent>,
    /// The statement lists that end with `return` and have no `break` or `continue`.
    returning: Vec<Extent>,
    pub(super) regions: Vec<Region<'a>>,
    pub(super) functions: Vec<&'a Node>,
}

impl<'a> Text<'a> {
    pub(super) fn of(params: &'a [Param], body: &'a [Node]) -> Self {
        let mut text = Text::default();
        for p in params {
            text.bind(&p.name, 0, !matches!(p.ty, TypeAnn::Ref { .. }));
        }
        text.list(body);
        text
    }

    /// Does a list that ends with `return`, without a jump out of a loop, hold `place`?
    pub(super) fn returns_around(&self, place: usize) -> bool {
        self.returning.iter().any(|r| (r.0..r.1).contains(&place))
    }

    /// Does no code read the value that `region` stores in `name`? A yes needs all of this: a
    /// `let` or a parameter by value binds the array; nothing borrows or captures it; no later
    /// turn of a loop around the region sees the value; and each read of the array stands before
    /// the region's end, after a statement of the function (`body`) that writes the whole array,
    /// after code that always returns around the region, in another branch or arm, or asks for
    /// an element that the region does not store in.
    pub(super) fn keeps(&self, region: &Region<'a>, name: &str, body: &[Node]) -> bool {
        let Some(binding) = find(&region.scope, name) else {
            return false;
        };
        if !self.bindings[binding].own || self.taken.contains(&binding) {
            return false;
        }
        let (start, end) = (region.node.span().start(), region.node.span().end());
        let inside = |s: &&Mention| s.binding == binding && (start..end).contains(&s.place);
        // `None`: a store at an index that only the run knows.
        let stored: Option<Vec<i64>> = self
            .stores
            .iter()
            .filter(inside)
            .map(|s| s.element)
            .collect();
        let mut later = body.iter().filter(|stmt| stmt.span().start() >= end);
        let cut = later.find(|stmt| writes(stmt, name));
        let cut = cut.map_or(usize::MAX, |stmt| stmt.span().end());
        // Code that returns around the region, inside its innermost loop, ends the function.
        // A list that starts where the loop starts holds the loop, so it is outside of it.
        let turn = region.loops.last().map_or(0, |l| l.0);
        let inside = |r: &&Extent| turn == 0 || r.0 > turn;
        let around = |r: &&Extent| inside(r) && r.0 <= start && end <= r.1;
        let limit = self.returning.iter().filter(around).map(|r| r.1).min();
        let unread = |r: &Mention| {
            r.place < end
                || r.place >= cut
                || limit.is_some_and(|limit| r.place >= limit)
                || region
                    .excluded
                    .iter()
                    .any(|x| (x.0..x.1).contains(&r.place))
                || r.element
                    .zip(stored.as_ref())
                    .is_some_and(|(element, stored)| !stored.contains(&element))
        };
        (limit.is_some() || self.no_later_turn_reads(region, binding, name))
            && self
                .reads
                .iter()
                .filter(|r| r.binding == binding)
                .all(unread)
    }

    /// Is the array bound inside the innermost loop around the region, or does a statement of
    /// that loop write it whole in each turn, with no read of it from the start of the outermost
    /// loop that it outlives to the end of that statement?
    fn no_later_turn_reads(&self, region: &Region<'a>, binding: usize, name: &str) -> bool {
        let place = self.bindings[binding].place;
        let outlived = region.loops.iter().find(|l| l.0 > place);
        let (Some(first), Some(inner)) = (outlived, region.loops.last()) else {
            return true;
        };
        let read = |end: usize| {
            let between = |r: &Mention| r.binding == binding && (first.0..end).contains(&r.place);
            self.reads.iter().any(between)
        };
        let mut whole = inner.1.iter().filter(|stmt| writes(stmt, name));
        whole.any(|stmt| !read(stmt.span().end()))
    }

    fn bind(&mut self, name: &'a str, place: usize, own: bool) {
        self.scope.push((name, self.bindings.len()));
        self.bindings.push(Binding { place, own });
    }

    fn mention(&self, name: &str, place: usize, element: Option<i64>) -> Option<Mention> {
        find(&self.scope, name).map(|binding| Mention {
            binding,
            place,
            element,
        })
    }

    fn scoped(&mut self, code: impl FnOnce(&mut Self)) {
        let mark = self.scope.len();
        code(self);
        self.scope.truncate(mark);
    }

    /// Walk `code`, which no run reaches together with the code at `others`.
    fn apart(&mut self, others: impl Iterator<Item = Extent>, code: impl FnOnce(&mut Self)) {
        let mark = self.excluded.len();
        self.excluded.extend(others);
        code(self);
        self.excluded.truncate(mark);
    }

    fn list(&mut self, stmts: &'a [Node]) {
        let jumps = |n: &Node| matches!(n, Node::Break { .. } | Node::Continue { .. });
        if matches!(stmts.last(), Some(Node::Return { .. }))
            && !stmts
                .iter()
                .any(|s| crate::type_checker::nerve_walk::any(s, &jumps))
        {
            self.returning.push(extent(stmts));
        }
        self.scoped(|text| stmts.iter().for_each(|stmt| text.node(stmt)));
    }

    fn pattern(&mut self, pattern: &'a Pattern, place: usize) {
        match pattern {
            Pattern::Ident(name) => self.bind(name, place, false),
            Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                parts.iter().for_each(|part| self.pattern(part, place));
            }
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|f| self.pattern(&f.1, place));
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    fn node(&mut self, node: &'a Node) {
        let start = node.span().start();
        match node {
            Node::FnDef(..) => self.functions.push(node),
            Node::Region { body, .. } => {
                self.regions.push(Region {
                    node,
                    scope: self.scope.clone(),
                    loops: self.loops.clone(),
                    excluded: self.excluded.clone(),
                });
                self.list(body);
            }
            Node::Block { stmts, .. } => self.list(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                let other = else_branch.as_deref().unwrap_or_default();
                self.apart([extent(other)].into_iter(), |text| text.list(then_branch));
                self.apart([extent(then_branch)].into_iter(), |text| text.list(other));
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee);
                for (at, arm) in arms.iter().enumerate() {
                    let others = arms.iter().enumerate().filter(|a| a.0 != at);
                    let others = others.flat_map(|(_, a)| a.guard.iter().chain([&a.body]));
                    let others = others.map(|n| (n.span().start(), n.span().end()));
                    self.scoped(|text| {
                        text.pattern(&arm.pattern, arm.span.start());
                        arm.guard.iter().for_each(|guard| text.node(guard));
                        text.apart(others, |text| text.node(&arm.body));
                    });
                }
            }
            Node::While { cond, body, .. } => {
                self.loops.push((start, body));
                self.node(cond);
                self.list(body);
                self.loops.pop();
            }
            Node::For {
                var,
                start: from,
                end,
                body,
                ..
            } => {
                self.loops.push((start, body));
                self.node(from);
                self.node(end);
                self.scoped(|text| {
                    text.bind(var, start, false);
                    text.list(body);
                });
                self.loops.pop();
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.loops.push((start, body));
                self.node(collection);
                self.scoped(|text| {
                    text.bind(var, start, false);
                    text.list(body);
                });
                self.loops.pop();
            }
            Node::Lit(Literal::Ident(name), _) => {
                let read = self.mention(name, start, None);
                self.reads.extend(read);
            }
            Node::IndexAccess {
                receiver, index, ..
            } => match &**receiver {
                Node::Lit(Literal::Ident(name), _) => {
                    let read = self.mention(name, receiver.span().start(), element(index));
                    self.reads.extend(read);
                    self.node(index);
                }
                _ => self.children(node),
            },
            // The array of a store is not read by it.
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => match &**receiver {
                Node::Lit(Literal::Ident(name), _) => {
                    let store = self.mention(name, start, element(index));
                    self.stores.extend(store);
                    self.node(index);
                    self.node(value);
                }
                _ => self.children(node),
            },
            Node::Let { name, value, .. } => {
                self.view(value);
                self.node(value);
                self.bind(name, start, true);
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value);
                names.iter().for_each(|name| self.bind(name, start, false));
            }
            Node::Assign { value, .. } => {
                self.view(value);
                self.node(value);
            }
            Node::Ref { inner, .. } => {
                self.take(inner);
                self.node(inner);
            }
            Node::Closure(data, _) => {
                let captured = data.captures.iter().filter_map(|n| find(&self.scope, n));
                let captured: Vec<usize> = captured.collect();
                self.taken.extend(captured);
                self.scoped(|text| {
                    for p in &data.params {
                        text.bind(&p.name, start, false);
                    }
                    text.list(&data.body);
                });
            }
            Node::CallGrad { wrt, .. } => {
                let wrt: Vec<usize> = wrt.iter().filter_map(|n| find(&self.scope, n)).collect();
                self.taken.extend(wrt);
                self.children(node);
            }
            _ => self.children(node),
        }
    }

    fn children(&mut self, node: &'a Node) {
        for child in node_children_ref(node) {
            self.node(child);
        }
    }

    /// `value` is a part of an array without a copy: the array gets another name. A plain copy
    /// keeps the value of before.
    fn view(&mut self, value: &'a Node) {
        match value {
            Node::Paren(inner, _) => self.view(inner),
            Node::SliceRange { receiver, .. } => self.take(receiver),
            _ => {}
        }
    }

    /// `value` is a variable, or a part of one, that is borrowed.
    fn take(&mut self, value: &'a Node) {
        match value {
            Node::Lit(Literal::Ident(name), _) => {
                let taken = find(&self.scope, name);
                self.taken.extend(taken);
            }
            Node::Paren(inner, _) | Node::Ref { inner, .. } => self.take(inner),
            Node::SliceRange { receiver, .. } => self.take(receiver),
            _ => {}
        }
    }
}
