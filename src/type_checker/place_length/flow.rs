// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a name surely holds at each point of a function, in the order of the program. An
//! assignment in an inner list can leave a shorter array in a name of a longer type. A use
//! behind such ways is judged with the shorter length only when every way leaves one; a mark of
//! one way alone is said as a warning at its assignment and says nothing later.

use std::collections::{BTreeMap, BTreeSet};

use super::super::{Env, Type, Walk};
use super::uses::Uses;
use super::{assigned, binds, may_leave, tails};
use crate::ast::{Literal, Node, Pattern, TypeAnn};

/// By name: the longest of the shorter lengths that the ways to here leave in it.
type Marks = BTreeMap<String, u32>;

#[derive(Default)]
pub(super) struct Flow {
    short: Marks,
    /// How many ways (branches, arms, loop bodies) lie around the statement that is walked.
    pub(super) depth: usize,
    /// By the place of a value: the shorter length that it has.
    pub(super) values: BTreeMap<usize, u32>,
    /// The names that the module shares: a call can give one of them another value.
    pub(super) shared: BTreeSet<String>,
}

/// The ways go together: a name holds a short value behind them only when each way leaves one.
fn joined(ends: &[Marks]) -> Marks {
    let Some((first, rest)) = ends.split_first() else {
        return Marks::new();
    };
    let mut out = first.clone();
    out.retain(|name, n| {
        rest.iter()
            .all(|end| end.get(name).map(|m| *n = (*n).max(*m)).is_some())
    });
    out
}

impl Walk<'_> {
    /// The value of a list of statements: the last one gets the wanted type.
    pub(in super::super) fn sequence(
        &mut self,
        nodes: &[Node],
        env: &mut Env,
        want: Option<&TypeAnn>,
    ) -> Type {
        let mut last = None;
        let mut hidden = Vec::new();
        let depth = self.names.flow.depth;
        for (i, node) in nodes.iter().enumerate() {
            let want = want.filter(|_| i + 1 == nodes.len());
            // Only the name of an array or a tuple can hold a shorter value. The uses are not
            // read for another one: that walks the rest of the list.
            let written = match node {
                Node::Let { ann: Some(ty), .. } => Some(self.aliases.resolve(ty)),
                Node::Assign { name, .. } => env.get(name).cloned(),
                _ => None,
            };
            if let Some(TypeAnn::Array { .. } | TypeAnn::Tuple { .. }) = written {
                self.follow(nodes, i);
            }
            last = self.visit(node, env, want);
            // A name that is made here is another one up to the end of this list.
            let made = match node {
                Node::Let { name, .. } | Node::Const { name, .. } => std::slice::from_ref(name),
                Node::LetTuple { names, .. } => names.as_slice(),
                _ => &[],
            };
            for name in made {
                hidden.push((name, self.names.flow.short.remove(name)));
            }
            // Behind a way out, the rest of the list is one way.
            if may_leave(node) {
                self.names.flow.depth = depth + 1;
            }
        }
        self.names.flow.depth = depth;
        for (name, mark) in hidden.into_iter().rev() {
            match mark {
                Some(mark) => self.names.flow.short.insert(name.clone(), mark),
                None => self.names.flow.short.remove(name),
            };
        }
        last
    }

    /// A branch, a loop, or the right side of `&&` and `||`.
    pub(in super::super) fn control(
        &mut self,
        node: &Node,
        env: &mut Env,
        want: Option<&TypeAnn>,
    ) -> Type {
        match node {
            Node::If {
                cond,
                then_branch,
                else_branch,
                span,
            } => {
                self.visit(cond, env, None);
                let other = else_branch.as_deref().unwrap_or_default();
                let pre = self.ways();
                let first = self.sequence(then_branch, &mut env.clone(), want);
                let then_end = self.way(&pre, then_branch, None);
                let next = self.sequence(other, &mut env.clone(), want);
                let other_end = self.way(&pre, other, None);
                self.meet(pre, &[then_end, other_end]);
                self.join(*span, want, first, next)
            }
            Node::While { cond, body, .. } => {
                self.visit(cond, env, None);
                self.round(None, body, |walk| {
                    walk.visit(cond, &mut env.clone(), None);
                    walk.sequence(body, &mut env.clone(), None)
                })
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.visit(start, env, None);
                self.visit(end, env, None);
                let mut inner = env.clone();
                inner.remove(var);
                self.round(Some(var), body, |walk| {
                    walk.sequence(body, &mut inner.clone(), None)
                });
                None
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.round(Some(var), body, |walk| {
                    walk.each(var, collection, body, env);
                    None
                });
                None
            }
            Node::Logical { left, right, .. } => {
                self.visit(left, env, None);
                let pre = self.ways();
                self.visit(right, env, None);
                let end = self.way(&pre, std::slice::from_ref(right.as_ref()), None);
                self.meet(pre.clone(), &[pre, end]);
                None
            }
            _ => None,
        }
    }

    /// A loop body. It may run no time at all, so a mark holds behind it only when the way
    /// around it has one too.
    fn round(
        &mut self,
        var: Option<&str>,
        body: &[Node],
        pass: impl FnOnce(&mut Self) -> Type,
    ) -> Type {
        let bound = var.map(|var| Pattern::Ident(var.to_string()));
        let pre = self.ways();
        if let Some(bound) = &bound {
            self.hide(bound);
        }
        let last = pass(self);
        let end = self.way(&pre, body, bound.as_ref());
        self.meet(pre.clone(), &[pre, end]);
        last
    }

    /// Ways start here: what each of them starts with.
    pub(in super::super) fn ways(&mut self) -> Marks {
        self.names.flow.depth += 1;
        self.names.flow.short.clone()
    }

    /// The names of `bound` are the way's own.
    pub(in super::super) fn hide(&mut self, bound: &Pattern) {
        let short = &mut self.names.flow.short;
        short.retain(|name, _| !binds(bound, name));
    }

    /// The end of one way. A way that can leave the list gives no new mark.
    pub(in super::super) fn way(
        &mut self,
        pre: &Marks,
        body: &[Node],
        bound: Option<&Pattern>,
    ) -> Marks {
        let mut end = std::mem::replace(&mut self.names.flow.short, pre.clone());
        if body.iter().any(may_leave) {
            let lost = assigned(body);
            end = pre.clone();
            end.retain(|name, _| !lost.contains(name));
        }
        if let Some(bound) = bound {
            let outer = pre.iter().filter(|(name, _)| binds(bound, name));
            end.extend(outer.map(|(name, mark)| (name.clone(), *mark)));
        }
        end
    }

    pub(in super::super) fn meet(&mut self, pre: Marks, ends: &[Marks]) {
        let flow = &mut self.names.flow;
        flow.depth -= 1;
        // A `match` with no arm has no end.
        flow.short = if ends.is_empty() { pre } else { joined(ends) };
    }

    /// The body of a function or a closure starts with no mark. What it assigns is not sure
    /// afterwards.
    pub(in super::super) fn apart(&mut self, body: &[Node], env: &mut Env, want: Option<&TypeAnn>) {
        let short = std::mem::take(&mut self.names.flow.short);
        let depth = std::mem::take(&mut self.names.flow.depth);
        self.sequence(body, env, want);
        let lost = assigned(body);
        self.names.flow.short = short;
        self.names.flow.short.retain(|name, _| !lost.contains(name));
        self.names.flow.depth = depth;
    }

    /// `name = value`: the name then has the length of this value.
    pub(in super::super) fn reassign(&mut self, name: &str, value: &Node, env: &mut Env) {
        let want = env.get(name).cloned();
        let mut places = Vec::new();
        tails(value, &mut places);
        // An assignment that no list holds has uses that are not followed.
        for at in &places {
            let unseen = || Uses {
                unseen: true,
                ..Uses::default()
            };
            self.names.uses.entry(*at).or_insert_with(unseen);
        }
        self.visit(value, env, want.as_ref());
        let flow = &mut self.names.flow;
        // The mark needs a short value from each place that can give the value.
        let short = places.iter().try_fold(0u32, |longest, at| {
            flow.values.get(at).map(|n| longest.max(*n))
        });
        let short = short.filter(|_| !places.is_empty() && !flow.shared.contains(name));
        match short {
            Some(n) => flow.short.insert(name.to_string(), n),
            None => flow.short.remove(name),
        };
    }

    /// A name that stands alone where a type is wanted may hold a shorter array there.
    pub(in super::super) fn note_use(&mut self, node: &Node, want: Option<&TypeAnn>) {
        let (Node::Lit(Literal::Ident(name), span), Some(_)) = (node, want) else {
            return;
        };
        // A use on a way of its own does not run each time.
        let flow = &self.names.flow;
        let mark = flow.short.get(name).filter(|_| flow.depth == 0).copied();
        if let Some(n) = mark {
            self.names.hold(span.start(), n);
        }
    }
}
