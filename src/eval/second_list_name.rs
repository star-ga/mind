// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A list literal with a computed element and no written type is a record of `std.vec` in the
//! build, so a second name of it shares its elements, and `mindc test` copies them. Where one
//! name is changed and another one is read behind it, the two would differ: such a second name is
//! refused. A literal of constants and a list with a written type say which one they are.

use std::collections::BTreeMap;

use super::lower::extract_const_i64;
use super::materialization::MaterializationRefusal;
use crate::ast::{Literal, Module, Node, Span};
use crate::parser::is_part_name;
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;
use crate::type_checker::nerve_walk::{for_each_child, walk};

/// A name, and how deep a value stands in the list that it has: 1 for the row `g[0]`, and -1 for
/// a list that has the value of the name as an element.
type Part<'a> = (&'a str, isize);

/// What one body does with its names, in the order of the text.
#[derive(Default)]
struct Body<'a> {
    /// The lists, and how many lists stand in each other: 2 for `[[1, 2], [3, 4]]`.
    lists: Vec<Part<'a>>,
    /// `(holder, part, place, plain)`: the holder got the value of the part. It is a list without
    /// a written type itself when it is `plain`.
    joins: Vec<(&'a str, Part<'a>, Span, bool)>,
    /// A name, how deep the list stands whose elements are changed, and the end of the statement.
    changes: Vec<(Part<'a>, usize)>,
    /// A name that is read, and whether an element or a method of it is.
    reads: Vec<(&'a str, usize, bool)>,
    loops: Vec<Span>,
    /// The parameters and the names of a `let` with a written type.
    typed: Vec<&'a str>,
    /// The names that a `let` or a `for` makes: from where, and the end of the block around it.
    fresh: Vec<(&'a str, usize, usize)>,
    /// The end of the innermost block, 0 in the body itself.
    block: usize,
    /// The part that each name of the parser stands for: `l[i]` in `l[i][f()] += v`. The place reads
    /// it before `f`, and it is no second name of the list. Each such name has a number of its own.
    held: BTreeMap<&'a str, Option<Part<'a>>>,
}

/// The refusal of the first second name in `module` that would share a change with a name that is
/// read.
pub(super) fn refusal(module: &Module) -> Option<MaterializationRefusal> {
    let mut functions = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| {
            if let Node::FnDef(function, _) = node {
                let params = function.params.iter().map(|param| param.name.as_str());
                functions.push((params.collect(), function.body.as_slice()));
            }
        });
    }
    functions.push((Vec::new(), module.items.as_slice()));
    let place = functions.into_iter().find_map(|(typed, stmts)| {
        let mut body = Body {
            typed,
            ..Body::default()
        };
        stmts.iter().for_each(|stmt| body.node(stmt));
        body.lists.iter().find_map(|list| body.shared(*list))
    })?;
    let (start, end) = (place.start(), place.end());
    Some(MaterializationRefusal::SecondListName { start, end })
}

fn name_of(node: &Node) -> Option<&str> {
    match node {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _) => name_of(inner),
        _ => None,
    }
}

/// The variable that a place is a part of, and the number of its indices: `p` and 1 in
/// `p.rows[1]`.
fn root(place: &Node) -> Option<Part<'_>> {
    match place {
        Node::IndexAccess { receiver, .. } => root(receiver).map(|(name, at)| (name, at + 1)),
        Node::FieldAccess { receiver, .. } => root(receiver),
        _ => name_of(place).map(|name| (name, 0)),
    }
}

fn changes_a_list(method: &str) -> bool {
    COLLECTION_MUTATORS.contains(&method) || matches!(method, "set" | "pop")
}

fn is_variant(callee: &str) -> bool {
    let name = callee.rsplit(['.', ':']).next().unwrap_or(callee);
    name.starts_with(|c: char| c.is_ascii_uppercase())
}

/// How many lists stand in each other in the literal `value`; 0 where it is no literal.
fn levels(value: &Node) -> isize {
    match value {
        Node::ArrayLit { elements, .. } => 1 + elements.iter().map(levels).min().unwrap_or(0),
        Node::Paren(inner, _) => levels(inner),
        _ => 0,
    }
}

fn is_computed_list(value: &Node) -> bool {
    match value {
        Node::ArrayLit { elements, .. } => elements.iter().any(|e| extract_const_i64(e).is_none()),
        Node::Paren(inner, _) => is_computed_list(inner),
        _ => false,
    }
}

/// The names whose value is `value` or a part of it, `at` levels below it.
fn parts<'a>(value: &'a Node, at: isize, out: &mut Vec<Part<'a>>) {
    match value {
        Node::ArrayLit { elements, .. } => elements.iter().for_each(|e| parts(e, at - 1, out)),
        Node::Tuple { elements, .. } => elements.iter().for_each(|e| parts(e, at, out)),
        Node::StructLit { fields, .. } => fields.iter().for_each(|f| parts(&f.value, at, out)),
        Node::Block { stmts, .. } => stmts.last().into_iter().for_each(|s| parts(s, at, out)),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let ends = [then_branch.last(), else_branch.iter().flatten().last()];
            ends.into_iter().flatten().for_each(|s| parts(s, at, out));
        }
        Node::Match { arms, .. } => arms.iter().for_each(|arm| parts(&arm.body, at, out)),
        // The value of a variant: `Some(a)`, `Shape.Rows(a)`.
        Node::Call { callee, args, .. } if is_variant(callee) => {
            args.iter().for_each(|arg| parts(arg, at, out));
        }
        Node::MethodCall { method, args, .. } if is_variant(method) => {
            args.iter().for_each(|arg| parts(arg, at, out));
        }
        _ => out.extend(root(value).map(|(name, deep)| (name, deep + at))),
    }
}

impl<'a> Body<'a> {
    /// [`root`], and behind a name of the parser the root of its part.
    fn root(&self, place: &'a Node) -> Option<Part<'a>> {
        let (name, at) = root(place)?;
        match self.held.get(name) {
            Some(part) => part.map(|(list, below)| (list, below + at)),
            None => Some((name, at)),
        }
    }

    /// `place` got `value`. A name gets the value itself, and a place with an index holds it as
    /// deep as it has indices.
    fn join(&mut self, place: Option<Part<'a>>, value: &'a Node, plain: bool, span: Span) {
        let Some((holder, deep)) = place else {
            return;
        };
        let mut names = Vec::new();
        parts(value, -deep, &mut names);
        let plain = plain && root(value).is_some();
        let joins = names.into_iter().map(|part| (holder, part, span, plain));
        self.joins.extend(joins);
    }

    fn node(&mut self, node: &'a Node) {
        match node {
            Node::FnDef(..) => return,
            Node::Lit(Literal::Ident(name), span) => self.reads.push((name, span.start(), false)),
            Node::Let { name, value, .. } if is_part_name(name) => {
                self.held.insert(name, self.root(value));
            }
            Node::Let {
                name,
                ann,
                value,
                span,
                ..
            } => {
                if ann.is_some() {
                    self.typed.push(name);
                } else if is_computed_list(value) {
                    self.lists.push((name, levels(value)));
                }
                self.fresh.push((name, span.start(), self.block));
                self.join(Some((name, 0)), value, ann.is_none(), *span);
            }
            Node::Assign { name, value, span } => {
                let plain = !self.typed.contains(&name.as_str());
                self.join(Some((name, 0)), value, plain, *span);
            }
            Node::LetTuple {
                names, value, span, ..
            } => names
                .iter()
                .for_each(|name| self.join(Some((name, 0)), value, false, *span)),
            Node::FieldAssign {
                receiver,
                value,
                span,
                ..
            } => self.join(root(receiver), value, false, *span),
            Node::IndexAssign {
                receiver,
                index,
                value,
                span,
            } => {
                let place = self.root(receiver);
                self.changes.extend(place.map(|list| (list, span.end())));
                self.join(place.map(|(name, at)| (name, at + 1)), value, false, *span);
                self.node(index);
                return self.node(value);
            }
            Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } if changes_a_list(method) => {
                let place = root(receiver);
                self.changes.extend(place.map(|list| (list, span.end())));
                for arg in args {
                    self.join(place.map(|(name, at)| (name, at + 1)), arg, false, *span);
                    self.node(arg);
                }
                return;
            }
            Node::IndexAccess { receiver, span, .. } | Node::MethodCall { receiver, span, .. } => {
                let read = self.root(receiver);
                let read = read.map(|(name, _)| (name, span.start(), true));
                self.reads.extend(read);
            }
            Node::For { span, .. } | Node::While { span, .. } => self.loops.push(*span),
            Node::ForEach {
                var,
                collection,
                span,
                ..
            } => {
                self.loops.push(*span);
                self.fresh.push((var, span.start(), span.end()));
                let row = root(collection).map(|(name, at)| (name, at + 1));
                let rows = row.map(|part| (var.as_str(), part, *span, true));
                self.joins.extend(rows);
            }
            _ => {}
        }
        let outer = self.block;
        if let Node::If { span, .. }
        | Node::Block { span, .. }
        | Node::Match { span, .. }
        | Node::Region { span, .. }
        | Node::For { span, .. }
        | Node::ForEach { span, .. }
        | Node::While { span, .. }
        | Node::Closure(_, span) = node
        {
            self.block = span.end();
        }
        for_each_child(node, &mut |child| self.node(child));
        self.block = outer;
    }

    /// Is there a new `let` of `name` between `from` and `then`? A name that a block makes is gone
    /// behind the block.
    fn made(&self, name: &str, from: usize, then: usize) -> bool {
        let mut made = self.fresh.iter().filter(|(of, ..)| *of == name);
        made.any(|(_, at, end)| from <= *at && *at < then && (*end == 0 || then <= *end))
    }

    /// Can `then` run behind `first`, with no new `let` of `name` on the way: it stands behind it,
    /// or one loop has both?
    fn follows(&self, first: usize, then: usize, name: &str) -> bool {
        let round = |l: &Span| {
            let has = |at: usize| l.start() <= at && at <= l.end();
            has(first) && has(then) && !self.made(name, l.start(), then)
        };
        (then > first && !self.made(name, first + 1, then)) || self.loops.iter().any(round)
    }

    /// The second name of `list` that shares a change with a name that is read behind it.
    fn shared(&self, (list, levels): Part<'a>) -> Option<Span> {
        // Each name that can hold the list or a row of it: how deep what it has stands in the
        // list, and whether it is a list without a written type.
        let mut holds = BTreeMap::from([(list, (0, true))]);
        let held = |holds: &BTreeMap<&str, (isize, bool)>, (name, below): &Part| {
            let (at, untyped) = holds.get(name).copied()?;
            (at + below < levels).then_some((at + below, untyped))
        };
        loop {
            let known = holds.len();
            for (holder, of, _, plain) in &self.joins {
                if let Some((at, untyped)) = held(&holds, of) {
                    holds.entry(holder).or_insert((at, untyped && *plain));
                }
            }
            if holds.len() == known {
                break;
            }
        }
        // `[row, row]`, or `rows.push(row)` in a loop: the name has the list at two places.
        let twice = |holder: &str| {
            let places = self.joins.iter().filter(|join| join.0 == holder);
            let places = places.filter(|join| held(&holds, &join.1).is_some_and(|(at, _)| at < 0));
            let mut places = places.map(|(_, (of, _), place, _)| (*of, place.start()));
            let again = |(of, at): (&str, usize)| self.follows(at, at, of);
            places.clone().count() > 1 || places.any(again)
        };
        let mut places = self.joins.iter();
        let place = places.find(|(holder, of, place, _)| {
            held(&holds, of).is_some()
                && self.changes.iter().any(|(changed, end)| {
                    let Some((at @ 0.., untyped)) = held(&holds, changed) else {
                        return false;
                    };
                    // 0.10.6 built a store through a name with a written type, but none into a row.
                    let untyped = untyped || changed.1 > 0;
                    let seen = |(read, then, element): &(&str, usize, bool)| {
                        // A name of a row does not see that another row takes its place.
                        let own = holds.get(read).filter(|(from, _)| *from <= at);
                        own.is_some_and(|(_, own)| untyped || (*own && *element))
                            && (*read != changed.0 || twice(read))
                            && self.follows(*end, *then, read)
                    };
                    *holder != of.0
                        && self.follows(place.start(), *end, changed.0)
                        && self.reads.iter().any(seen)
                })
        });
        place.map(|(_, _, place, _)| *place)
    }
}
