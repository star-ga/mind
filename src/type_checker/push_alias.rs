// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The warning `push_alias`: a push of std changes its first argument in place and gives that
//! value back, so another name for the result and the old name, when it is read again, share it.
// Rust today; the MIND replacement is the type pass of the self-hosted checker.
#![cfg(feature = "std-surface")]

mod live;
mod parts;
mod second_name;
mod strict;
use std::collections::{BTreeMap, BTreeSet};
pub(crate) use strict::second_name_of_a_change;

use super::{Pretty, nerve_walk};
use crate::ast::{Module, Node};
use live::Live;
use parts::{Jump, Open, bound, declared, jump, own_functions, path, push_of, report};
use second_name::{Changed, Join, Same, changed, changing};
use strict::Changing;

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let own = own_functions(module);
    let mut walk = Walk {
        // The modules of std change what they are given, as their callers know.
        changing: (!in_std()).then(|| changing(module, &own, false)),
        own,
        ..Walk::default()
    };
    module.items.iter().for_each(|item| walk.node(item));
    report(walk.found, src, file, errors);
}

fn in_std() -> bool {
    let path = crate::qualified_enums::current_module_path();
    path.is_some_and(|path| path.trim_start_matches("crate.").starts_with("std."))
}

#[derive(Default)]
struct Walk {
    /// The functions of the program: none of them is a push of std.
    own: BTreeSet<String>,
    /// The functions of the file that change a text that they are given; `None` in std.
    changing: Option<Changing>,
    /// The names that share one value.
    same: Same,
    /// The names that the function binds. A constant gives each name a value of its own.
    locals: BTreeSet<String>,
    open: Live,
    found: BTreeMap<(usize, usize), String>,
    /// In the second round of a loop, an inner loop runs one time.
    again: bool,
    /// What a `break` leaves open: it goes on behind the loop.
    broken: Vec<Open>,
    /// The names that a way to a `break` joined: they are joined behind the loop.
    parted: Vec<Join>,
    /// What a `continue` leaves open: it goes on to the top of the loop.
    continued: Vec<Open>,
    /// The names that a way to a `continue` joined: they are joined at the top of the loop.
    turned: Vec<Join>,
    /// The names that the ways around this place declare, from the head of its loop on.
    scope: BTreeSet<String>,
    /// The rule of the native back end.
    strict: Option<strict::Strict>,
}

/// One way through a part of a function: the names that it binds, then its parts.
type Way<'a> = (Vec<&'a str>, Vec<&'a Node>);

impl Walk {
    fn node(&mut self, node: &Node) {
        if let Some(read) = path(node) {
            self.open.read(&read, &mut self.found);
            return;
        }
        match node {
            Node::Let { name, value, .. } | Node::Assign { name, value, .. } => {
                self.node(value);
                self.take(value, Some(name.clone()));
                self.locals.insert(name.clone());
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value);
                names.iter().for_each(|name| self.open.kill(name));
                names.iter().for_each(|name| self.same.forget(name));
                self.locals.extend(names.iter().cloned());
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                // Writing one field reads no other part of the record.
                let target = path(receiver).map(|of| format!("{of}.{field}"));
                if target.is_none() {
                    self.node(receiver);
                }
                self.node(value);
                self.take(value, target);
            }
            Node::IndexAssign { value, .. } => {
                nerve_walk::for_each_child(node, &mut |child| self.node(child));
                self.take(value, None);
            }
            Node::StructLit { fields, .. } => {
                for field in fields {
                    self.node(&field.value);
                    self.take(&field.value, None);
                }
            }
            Node::FnDef(fd, _) => {
                let outer = std::mem::take(&mut self.open);
                let same = std::mem::take(&mut self.same);
                let params = fd.params.iter().map(|param| param.name.clone()).collect();
                let locals = std::mem::replace(&mut self.locals, params);
                fd.body.iter().for_each(|stmt| self.node(stmt));
                self.open = outer;
                self.same = same;
                self.locals = locals;
            }
            Node::Const { name, value, .. } => {
                self.node(value);
                self.open.kill(name);
                self.same.forget(name);
            }
            Node::Block { stmts, .. } => self.branches(&[(Vec::new(), stmts.iter().collect())]),
            Node::Region { body, .. } => self.branches(&[(Vec::new(), body.iter().collect())]),
            Node::Closure(data, _) => {
                // A `return` in it ends the closure alone.
                let params: Vec<_> = data.params.iter().map(|p| p.name.as_str()).collect();
                let body: Vec<_> = data.body.iter().collect();
                let left = self.way(&params, &body);
                self.add(left);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                let other = else_branch.as_deref().unwrap_or_default();
                let ways = [then_branch.as_slice(), other];
                self.branches(&ways.map(|body| (Vec::new(), body.iter().collect::<Vec<_>>())));
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee);
                let ways = arms.iter().map(|arm| {
                    let parts = arm.guard.iter().chain([&arm.body]);
                    (bound(&arm.pattern), parts.collect())
                });
                self.branches(&ways.collect::<Vec<_>>());
            }
            Node::While { body, .. } => self.looped(node, &[], body),
            Node::For { var, body, .. } | Node::ForEach { var, body, .. } => {
                self.looped(node, &[var.as_str()], body);
            }
            _ => nerve_walk::for_each_child(node, &mut |child| {
                self.node(child);
                // The push is an operand or an argument: its text goes on without the name.
                if let Some(change) = self.changed(child) {
                    self.open.add(change.open(child));
                }
            }),
        }
        self.others(node);
        self.hold_parts(node);
    }

    fn changed(&self, node: &Node) -> Option<Changed> {
        changed(&self.own, self.changing.as_ref()?, node)
    }

    /// `node` changes a text or a map: each other name of it reads the change.
    fn others(&mut self, node: &Node) {
        let Some(change) = self.changed(node) else {
            return;
        };
        for other in self.same.others(&change.path) {
            let open = change.open_on(node, other);
            if strict::is_unseen(other) {
                self.found.insert(open.at, open.message);
            } else {
                self.open.add(open);
            }
        }
    }

    /// A second round reads what the first one left open at its end or at a `continue`. What
    /// a `break` leaves open goes on behind the loop alone.
    fn looped(&mut self, node: &Node, binds: &[&str], body: &[Node]) {
        let broken = std::mem::take(&mut self.broken);
        let continued = std::mem::take(&mut self.continued);
        let parted = std::mem::take(&mut self.parted);
        let turned = std::mem::take(&mut self.turned);
        let scope = std::mem::take(&mut self.scope);
        let (mark, shared) = (self.open.mark(), self.same.mark().1);
        self.round(node, binds, body);
        if !self.again && (!self.open.since(mark).is_empty() || self.same.joined_since(shared)) {
            self.again = true;
            self.round(node, binds, body);
            self.again = false;
        }
        let left = std::mem::replace(&mut self.broken, broken);
        self.add(left);
        self.continued = continued;
        self.turned = turned;
        self.scope = scope;
        for (name, of) in std::mem::replace(&mut self.parted, parted) {
            self.same.forget(&name);
            self.same.add(&name, &of);
        }
    }

    fn round(&mut self, node: &Node, binds: &[&str], body: &[Node]) {
        nerve_walk::for_each_child(node, &mut |child| {
            if !body.iter().any(|stmt| std::ptr::eq(stmt, child)) {
                self.node(child);
            }
        });
        self.branches(&[(binds.to_vec(), body.iter().collect())]);
        let top = std::mem::take(&mut self.continued);
        self.add(top);
        // The ways to a `continue` go to the top. A value that a name got later on the way
        // round the loop stays.
        for (name, of) in std::mem::take(&mut self.turned) {
            if self.same.others(&name).next().is_none() {
                self.same.add(&name, &of);
            }
        }
    }

    /// Each way starts from what is open and joined here: no other way ran before it. What it
    /// assigns or hides stays in it; a push that it leaves open goes on behind it, behind the
    /// loop after `break`, to the top of the loop after `continue`, and nowhere after `return`.
    /// The names that it joins go the same way.
    fn branches(&mut self, ways: &[Way<'_>]) {
        let mut after = Vec::new();
        let mut joined = Vec::new();
        for (binds, parts) in ways {
            let mark = self.same.mark();
            let left = self.way(binds, parts);
            let steps = self.same.undo(mark);
            match parts.last().and_then(|last| jump(last)) {
                None => {
                    after.extend(left);
                    joined.extend(steps);
                }
                Some(Jump::Return) => {}
                Some(Jump::Break) => self.broken.extend(left),
                Some(Jump::Continue) => self.continued.extend(left),
            }
        }
        self.add(after);
        self.same.redo(joined);
    }

    /// Walk one way and put back what was open before it. The result is each push that it
    /// left open, but none on a name that it binds or declares.
    fn way(&mut self, binds: &[&str], parts: &[&Node]) -> Vec<Open> {
        let (mark, start) = (self.open.mark(), self.same.mark().1);
        binds.iter().for_each(|name| self.open.kill(name));
        binds.iter().for_each(|name| self.hold(name));
        self.locals
            .extend(binds.iter().map(|name| name.to_string()));
        let own = parts.iter().flat_map(|part| declared(part));
        let own: BTreeSet<&str> = binds.iter().copied().chain(own).collect();
        let names = own.iter().copied();
        let new: Vec<&str> = names
            .filter(|name| self.scope.insert(name.to_string()))
            .collect();
        for part in parts {
            self.node(part);
            self.change_at_end(part);
        }
        // A jump takes the joins of its way with it, before the names of the way are gone.
        match parts.last().and_then(|last| jump(last)) {
            Some(Jump::Break) => self.parted.extend(self.same.held(start, &self.scope)),
            Some(Jump::Continue) => self.turned.extend(self.same.held(start, &self.scope)),
            Some(Jump::Return) | None => {}
        }
        new.iter().for_each(|name| {
            self.scope.remove(*name);
        });
        let mut left = self.open.since(mark);
        self.open.undo(mark);
        left.retain(|o| !own.contains(o.path.split('.').next().unwrap_or_default()));
        own.iter().for_each(|name| self.same.forget(name));
        left
    }

    fn add(&mut self, pushes: Vec<Open>) {
        pushes.into_iter().for_each(|push| self.open.add(push));
    }

    /// `target` (`None`: a place that is no path) takes `value`.
    fn take(&mut self, value: &Node, target: Option<String>) {
        let push = push_of(&self.own, value);
        let change = self.changed(value);
        let back = change.as_ref().filter(|change| change.gives_it_back());
        let of = back.map(|change| change.path.clone()).or(path(value));
        let given = change.map(|change| change.open(value));
        let push = push.or(given);
        let push = push.filter(|o| target.as_ref() != Some(&o.path));
        self.add(push.into_iter().collect());
        let Some(target) = target else {
            return;
        };
        self.open.kill(&target);
        // Its own push gives a name the value that it had.
        if of.as_ref() == Some(&target) {
            return;
        }
        self.same.forget(&target);
        let local = |of: &String| {
            let root = of.split('.').next().unwrap_or_default();
            self.changing.is_some() && self.locals.contains(root)
        };
        if let Some(of) = of.filter(local) {
            self.same.add(&target, &of);
        }
    }
}
