// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Is a name assigned on every path of a function before the function reads it?
//!
//! One walk over the body for one name, with "certainly assigned" as its state: two branches
//! meet by AND; `return`, `break` and `continue` end a path. A loop body counts as not run,
//! except in `while true` and in a `for` with two literal bounds that runs at least once.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use crate::ast::{Literal, MatchArm, Node, Pattern};
use crate::eval::closures::node_children_ref;

/// Tells whether one arm of a `match` surely runs.
type Covers<'a> = dyn Fn(&[MatchArm]) -> bool + 'a;

/// Does `body` assign `name`, and is it assigned wherever the body reads it?
pub(super) fn owns(body: &[Node], params: &[&str], name: &str, covers: &Covers<'_>) -> bool {
    let mut walk = Walk {
        name,
        covers,
        hidden: params.contains(&name),
        exits: Vec::new(),
        assigns: false,
        read_first: false,
    };
    walk.list(body, false);
    walk.assigns && !walk.read_first
}

struct Walk<'a, 'c> {
    name: &'a str,
    covers: &'a Covers<'c>,
    /// The code binds the name itself here: a `let`, a loop or a pattern name.
    hidden: bool,
    /// For each loop around the code: is the name assigned at every `break`, at every `continue`?
    exits: Vec<[bool; 2]>,
    assigns: bool,
    read_first: bool,
}

impl Walk<'_, '_> {
    /// A read of `name` where `set` says whether it is certainly assigned.
    fn read(&mut self, name: &str, set: bool) {
        self.read_first |= !set && !self.hidden && name == self.name;
    }

    /// Statements of one scope. Takes and gives the state.
    fn list(&mut self, stmts: &[Node], set: bool) -> bool {
        self.bound(false, |walk| {
            stmts.iter().fold(set, |set, stmt| walk.node(stmt, set))
        })
    }

    /// Run `code` in a scope of its own, where `binds` says that it binds the name.
    fn bound(&mut self, binds: bool, code: impl FnOnce(&mut Self) -> bool) -> bool {
        let outer = self.hidden;
        self.hidden |= binds;
        let set = code(self);
        self.hidden = outer;
        set
    }

    /// A loop body: the state at its end, at its breaks and at its continues.
    fn loop_body(&mut self, binds: bool, body: &[Node], set: bool) -> (bool, [bool; 2]) {
        self.exits.push([true; 2]);
        let end = self.bound(binds, |walk| walk.list(body, set));
        (end, self.exits.pop().unwrap_or([set; 2]))
    }

    /// `break` (0) or `continue` (1): the path ends here.
    #[cfg(feature = "std-surface")]
    fn leave(&mut self, way: usize, set: bool) -> bool {
        if let Some(exits) = self.exits.last_mut() {
            exits[way] &= set;
        }
        true
    }

    fn node(&mut self, node: &Node, set: bool) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => {
                self.read(name, set);
                set
            }
            Node::Let { name, value, .. } => {
                let set = self.node(value, set);
                self.hidden |= name == self.name;
                set
            }
            Node::LetTuple { names, value, .. } => {
                let set = self.node(value, set);
                self.hidden |= names.iter().any(|n| n == self.name);
                set
            }
            Node::Assign { name, value, .. } => {
                let set = self.node(value, set);
                let here = !self.hidden && name == self.name;
                self.assigns |= here;
                set || here
            }
            Node::Call { callee, args, .. } => {
                self.read(callee, set);
                args.iter().fold(set, |set, arg| self.node(arg, set))
            }
            Node::CallGrad { loss, wrt, .. } => {
                wrt.iter().for_each(|name| self.read(name, set));
                self.node(loss, set)
            }
            Node::Closure(closure, _) => {
                closure.captures.iter().for_each(|n| self.read(n, set));
                set
            }
            Node::Return { value, .. } => {
                if let Some(value) = value {
                    self.node(value, set);
                }
                true
            }
            #[cfg(feature = "std-surface")]
            Node::Break { .. } => self.leave(0, set),
            #[cfg(feature = "std-surface")]
            Node::Continue { .. } => self.leave(1, set),
            Node::Block { stmts, .. } => self.list(stmts, set),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.list(body, set),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let set = self.node(cond, set);
                let then = self.list(then_branch, set);
                let other = self.list(else_branch.as_deref().unwrap_or_default(), set);
                then && other
            }
            // The right side may not run.
            Node::Logical { left, right, .. } => {
                let set = self.node(left, set);
                self.node(right, set);
                set
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                let set = self.node(cond, set);
                let (_, [at_breaks, _]) = self.loop_body(false, body, set);
                // `while true` ends only at a `break`.
                match &**cond {
                    Node::Lit(Literal::Int(value), _) if *value != 0 => at_breaks,
                    _ => set,
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                let set = self.node(start, set);
                let set = self.node(end, set);
                let (last, [breaks, continues]) = self.loop_body(var == self.name, body, set);
                match (&**start, &**end) {
                    (Node::Lit(Literal::Int(low), _), Node::Lit(Literal::Int(high), _))
                        if low < high =>
                    {
                        last && breaks && continues
                    }
                    _ => set,
                }
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                let set = self.node(collection, set);
                self.loop_body(var == self.name, body, set);
                set
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let set = self.node(scrutinee, set);
                let mut every_arm = true;
                for arm in arms {
                    every_arm &= self.bound(binds(&arm.pattern, self.name), |walk| {
                        let set = arm.guard.as_ref().map_or(set, |g| walk.node(g, set));
                        walk.node(&arm.body, set)
                    });
                }
                every_arm && (set || (self.covers)(arms))
            }
            _ => node_children_ref(node)
                .into_iter()
                .fold(set, |set, child| self.node(child, set)),
        }
    }
}

fn binds(pattern: &Pattern, name: &str) -> bool {
    match pattern {
        Pattern::Ident(own) => own == name,
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter().any(|part| binds(part, name))
        }
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, part)| binds(part, name)),
        Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}
