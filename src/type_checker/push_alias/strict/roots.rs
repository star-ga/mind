// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The root of a changed value. A change of std is taken when
//! - its first argument is a value that no name has yet, or
//! - its result goes back to the name of that argument (`a = vec_push(a, x)`), that name is a local
//!   whose values were new, and each other holder of the value (a second name, a field, a cell, a
//!   result, a function that keeps it) stands in the text behind every change of the name, with no
//!   loop around both. A loop around the `let` of the name does not count: each round has a name
//!   of its own.
//!
//! Every other change is refused, also one that would be right. The order of the text is enough
//! for this rule: no way through the program runs a later statement in front of an earlier one but
//! a loop. What a function of the program does with a parameter is read from its body.

use std::collections::BTreeSet;

use super::bare;
use super::table::{changes_first, gives_new, only_reads};
use crate::ast::{FnDefData, Literal, Module, Node};
use crate::type_checker::nerve_walk::for_each_child;
use crate::type_checker::push_alias::parts::bound;

/// A place in the text and the loops around it.
struct At {
    start: usize,
    end: usize,
    loops: Vec<usize>,
}

#[derive(Default)]
struct Var {
    /// A `let` of the function: no parameter, no name of a loop or of a pattern.
    local: bool,
    /// The count of the loops around the declaration.
    depth: usize,
    /// The changes whose result goes back to the name.
    changes: Vec<At>,
    /// The places where something else gets the value, or where the name gets another one's.
    holders: Vec<At>,
    /// Holders that are no `return` of the value.
    kept: bool,
}

/// What the functions of the program do, for a call of one.
struct Known<'a> {
    own: &'a BTreeSet<String>,
    /// The parameters that a function keeps, changes or gives back.
    keeps: BTreeSet<(String, usize)>,
    /// The functions with a result that a name or a field may still have.
    old: BTreeSet<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// Read, or dropped: nothing has the value behind this place.
    Read,
    Keep,
    /// The result of the function.
    Give,
}

struct Body<'a> {
    known: &'a Known<'a>,
    vars: Vec<Var>,
    /// The names of each block around the place, the innermost one last.
    scopes: Vec<Vec<(String, usize)>>,
    loops: Vec<usize>,
    refused: BTreeSet<usize>,
    /// The names that a result is, and whether a result is an old value of another form.
    given: Vec<usize>,
    gives_old: bool,
}

/// The places of the changes that the rule does not take.
pub(super) fn refused(module: &Module, own: &BTreeSet<String>) -> BTreeSet<usize> {
    let functions = module.items.iter().filter_map(|item| match item {
        Node::FnDef(fd, _) => Some(&**fd),
        _ => None,
    });
    let functions: Vec<&FnDefData> = functions.collect();
    let mut known = Known {
        own,
        keeps: BTreeSet::new(),
        old: BTreeSet::new(),
    };
    // Each round can only find more keepers, so it ends.
    loop {
        let (mut keeps, mut old, mut refused) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for fd in &functions {
            let body = Body::of(fd, &known);
            for at in 0..fd.params.len() {
                let var = &body.vars[at];
                if !(var.changes.is_empty() && var.holders.is_empty()) {
                    keeps.insert((fd.name.clone(), at));
                }
            }
            if body.gives_old {
                old.insert(fd.name.clone());
            }
            refused.extend(body.refused);
        }
        if keeps == known.keeps && old == known.old {
            return refused;
        }
        (known.keeps, known.old) = (keeps, old);
    }
}

impl<'a> Body<'a> {
    fn of(fd: &FnDefData, known: &'a Known<'a>) -> Self {
        let mut body = Body {
            known,
            vars: Vec::new(),
            scopes: vec![Vec::new()],
            loops: Vec::new(),
            refused: BTreeSet::new(),
            given: Vec::new(),
            gives_old: false,
        };
        for param in &fd.params {
            body.declare(&param.name, false);
        }
        let result = match fd.ret_type {
            Some(_) => Use::Give,
            None => Use::Read,
        };
        body.block(&fd.body, result);
        for var in &body.vars {
            let bad = |change: &&At| {
                let round = change.loops.get(var.depth);
                let meets = |holder: &At| round.is_some() && holder.loops.get(var.depth) == round;
                let holds = |holder: &At| holder.start < change.end || meets(holder);
                !var.local || var.holders.iter().any(holds)
            };
            let bad = var.changes.iter().filter(bad).map(|change| change.start);
            body.refused.extend(bad);
        }
        let shared = |var: &usize| !body.vars[*var].local || body.vars[*var].kept;
        body.gives_old |= body.given.iter().any(shared);
        body
    }

    fn declare(&mut self, name: &str, local: bool) -> usize {
        self.vars.push(Var {
            local,
            depth: self.loops.len(),
            ..Var::default()
        });
        let var = self.vars.len() - 1;
        if let Some(scope) = self.scopes.last_mut() {
            scope.push((name.to_string(), var));
        }
        var
    }

    fn var(&self, name: &str) -> Option<usize> {
        let mut names = self
            .scopes
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev());
        names.find(|(of, _)| of == name).map(|(_, var)| *var)
    }

    fn at(&self, node: &Node) -> At {
        let span = node.span();
        At {
            start: span.start(),
            end: span.end(),
            loops: self.loops.clone(),
        }
    }

    fn holder(&mut self, var: usize, node: &Node, given: bool) {
        let at = self.at(node);
        self.vars[var].holders.push(at);
        self.vars[var].kept |= !given;
    }

    /// The first argument of `node`, when it is a call of std that changes it.
    fn changed<'n>(&self, node: &'n Node) -> Option<&'n Node> {
        match bare(node) {
            Node::Call { callee, args, .. }
                if changes_first(callee) && !self.known.own.contains(callee) =>
            {
                args.first()
            }
            _ => None,
        }
    }

    /// The name at the root of a chain of changes.
    fn root<'n>(&self, node: &'n Node) -> Option<&'n str> {
        let mut of = self.changed(node)?;
        while let Some(inner) = self.changed(of) {
            of = inner;
        }
        match bare(of) {
            Node::Lit(Literal::Ident(name), _) => Some(name),
            _ => None,
        }
    }

    /// Does no name, field or cell have the value of `node`?
    fn is_new(&self, node: &Node) -> bool {
        if let Some(of) = self.changed(node) {
            return self.is_new(of);
        }
        let ends_new = |body: &[Node]| body.last().is_some_and(|last| self.is_new(last));
        match bare(node) {
            Node::Lit(literal, _) => !matches!(literal, Literal::Ident(_)),
            Node::StructLit { .. } => true,
            Node::Call { callee, .. } if self.known.own.contains(callee) => {
                !self.known.old.contains(callee)
            }
            Node::Call { callee, .. } => gives_new(callee),
            Node::If {
                then_branch,
                else_branch: Some(other),
                ..
            } => ends_new(then_branch) && ends_new(other),
            _ => false,
        }
    }

    fn block(&mut self, body: &[Node], last: Use) {
        self.scopes.push(Vec::new());
        for (at, node) in body.iter().enumerate() {
            let of = if at + 1 == body.len() {
                last
            } else {
                Use::Read
            };
            self.node(node, of);
        }
        self.scopes.pop();
    }

    fn looped(&mut self, node: &Node, names: &[&str], body: &[Node]) {
        self.loops.push(node.span().start());
        if let Node::While { cond, .. } = node {
            self.node(cond, Use::Read);
        }
        self.scopes.push(Vec::new());
        for name in names {
            self.declare(name, false);
        }
        self.block(body, Use::Read);
        self.scopes.pop();
        self.loops.pop();
    }

    /// The parts of a chain of changes behind its root.
    fn chain(&mut self, node: &Node) {
        let Node::Call { callee, args, .. } = bare(node) else {
            return;
        };
        if let Some((first, rest)) = args.split_first() {
            if self.changed(first).is_some() {
                self.chain(first);
            } else if !matches!(bare(first), Node::Lit(Literal::Ident(_), _)) {
                self.node(first, Use::Read);
            }
            for (at, arg) in rest.iter().enumerate() {
                self.argument(callee, at + 1, arg);
            }
        }
    }

    fn argument(&mut self, callee: &str, at: usize, arg: &Node) {
        let reads = if self.known.own.contains(callee) {
            !self.known.keeps.contains(&(callee.to_string(), at))
        } else {
            only_reads(callee, at)
        };
        self.node(arg, if reads { Use::Read } else { Use::Keep });
    }

    /// `name = value`, or `let name = value` with `hides`: the block has a `let` of the name.
    fn bind(&mut self, name: &str, value: &Node, of: Option<usize>, node: &Node) {
        if let (Some(var), true) = (of, self.root(value) == Some(name)) {
            let at = self.at(value);
            self.vars[var].changes.push(at);
            return self.chain(value);
        }
        self.node(value, Use::Keep);
        let new = self.is_new(value);
        let var = match (node, of) {
            (Node::Assign { .. }, Some(var)) => var,
            _ => self.declare(name, matches!(node, Node::Let { .. })),
        };
        if !new {
            self.holder(var, node, false);
        }
    }

    fn node(&mut self, node: &Node, of: Use) {
        // A name and the end of a way are judged below, where they stand.
        let ends = matches!(
            node,
            Node::Lit(Literal::Ident(_), _)
                | Node::Paren(..)
                | Node::Ref { .. }
                | Node::If { .. }
                | Node::Match { .. }
                | Node::Block { .. }
                | Node::Region { .. }
                | Node::Return { .. }
        );
        self.gives_old |= of == Use::Give && !ends && !self.is_new(node);
        if self.changed(node).is_some() {
            // The result goes to no name, or to another one than the root.
            if !self.is_new(node) {
                self.refused.insert(bare(node).span().start());
            }
            return self.chain(node);
        }
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                let var = self.var(name).filter(|_| of != Use::Read);
                if let Some(var) = var {
                    self.holder(var, node, of == Use::Give);
                }
                if of == Use::Give {
                    self.given.extend(var);
                    self.gives_old |= var.is_none();
                }
            }
            Node::Paren(inner, _) | Node::Ref { inner, .. } => self.node(inner, of),
            Node::Let { name, value, .. } => {
                let here = self.scopes.last().into_iter().flatten().rev();
                let hidden = here.clone().find(|(of, _)| of == name).map(|(_, var)| *var);
                self.bind(name, value, hidden, node);
            }
            Node::Assign { name, value, .. } => self.bind(name, value, self.var(name), node),
            Node::LetTuple { names, value, .. } => {
                self.node(value, Use::Keep);
                for name in names {
                    self.declare(name, false);
                }
            }
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    self.node(value, Use::Give);
                }
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond, Use::Read);
                self.block(then_branch, of);
                self.block(else_branch.as_deref().unwrap_or_default(), of);
            }
            Node::While { body, .. } => self.looped(node, &[], body),
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start, Use::Read);
                self.node(end, Use::Read);
                self.looped(node, &[var.as_str()], body);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection, Use::Keep);
                self.looped(node, &[var.as_str()], body);
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee, Use::Keep);
                for arm in arms {
                    self.scopes.push(Vec::new());
                    for name in bound(&arm.pattern) {
                        self.declare(name, false);
                    }
                    arm.guard
                        .iter()
                        .for_each(|guard| self.node(guard, Use::Read));
                    self.node(&arm.body, of);
                    self.scopes.pop();
                }
            }
            Node::Block { stmts, .. } => self.block(stmts, of),
            Node::Region { body, .. } => self.block(body, of),
            Node::Call { callee, args, .. } => {
                for (at, arg) in args.iter().enumerate() {
                    self.argument(callee, at, arg);
                }
            }
            // A field or an element of the value, a print and an operator read it.
            Node::FieldAccess { receiver, .. } => self.node(receiver, Use::Read),
            Node::MethodCall { receiver, args, .. } => {
                self.node(receiver, Use::Read);
                args.iter().for_each(|arg| self.node(arg, Use::Keep));
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                self.node(receiver, Use::Read);
                self.node(index, Use::Read);
            }
            Node::Print { .. }
            | Node::Binary { .. }
            | Node::Bitwise { .. }
            | Node::Logical { .. }
            | Node::Not { .. }
            | Node::Neg { .. } => for_each_child(node, &mut |child| self.node(child, Use::Read)),
            Node::FieldAssign {
                receiver, value, ..
            } => {
                self.node(receiver, Use::Read);
                self.node(value, Use::Keep);
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                self.node(receiver, Use::Read);
                self.node(index, Use::Read);
                self.node(value, Use::Keep);
            }
            _ => for_each_child(node, &mut |child| self.node(child, Use::Keep)),
        }
    }
}

/// The number of a parameter by the name of its function, for the test of the table.
#[cfg(test)]
pub(super) fn changed_parameters(module: &Module) -> std::collections::BTreeMap<String, usize> {
    let own = BTreeSet::new();
    let known = Known {
        own: &own,
        keeps: BTreeSet::new(),
        old: BTreeSet::new(),
    };
    let functions = module.items.iter().filter_map(|item| match item {
        Node::FnDef(fd, _) => Some(fd),
        _ => None,
    });
    let changed = functions.filter_map(|fd| {
        let body = Body::of(fd, &known);
        let at = (0..fd.params.len()).find(|at| !body.vars[*at].changes.is_empty())?;
        Some((fd.name.clone(), at))
    });
    changed.collect()
}
