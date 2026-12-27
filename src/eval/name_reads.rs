// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! After which regions of a function does a name get read before it has a new value?
//! One walk from the end to the start: `after` says that the code behind a node may read the name.

use std::collections::HashSet;
use std::mem::replace;

use crate::ast::{Literal, LogicalOp, Node, Pattern};
use crate::eval::closures::node_children_ref;
use crate::type_checker::nerve_walk;

/// The starts of the regions of a function body after which the name is read.
#[derive(Default)]
pub(crate) struct After {
    pub(crate) regions: HashSet<usize>,
}

pub(crate) fn read_after(body: &[Node], name: &str) -> After {
    let mut walk = Live::of(name);
    walk.list(body, false);
    walk.found
}

/// Does `body` read the `name` that stands around it?
pub(crate) fn reads(body: &[Node], name: &str) -> bool {
    Live::of(name).list(body, false)
}

struct Live<'a> {
    name: &'a str,
    /// Is the name read after the loop around this place, and in its next turn?
    brk: bool,
    cont: bool,
    found: After,
}

impl<'a> Live<'a> {
    fn of(name: &'a str) -> Self {
        Live {
            name,
            brk: false,
            cont: false,
            found: After::default(),
        }
    }

    /// Is the name read from the start of these statements on? A `let` of the name ends the
    /// reads of the outer variable; only a jump behind it leaves with that variable.
    fn list(&mut self, stmts: &[Node], after: bool) -> bool {
        let Some((at, value)) = stmts.iter().enumerate().find_map(|(at, stmt)| match stmt {
            Node::Let { name, value, .. } if name == self.name => Some((at, value)),
            Node::LetTuple { names, value, .. } if names.iter().any(|n| n == self.name) => {
                Some((at, value))
            }
            _ => None,
        }) else {
            return self.backwards(stmts, after);
        };
        let rest = &stmts[at + 1..];
        let out = after || self.jumps(rest);
        self.hidden(|walk| walk.list(rest, false));
        let before = self.node(value, out);
        self.backwards(&stmts[..at], before)
    }

    /// Does a jump of `code`, where the name is another variable, go to code that reads it?
    fn jumps(&self, code: &[Node]) -> bool {
        let jumps = |jump: fn(&Node) -> bool| code.iter().any(|s| nerve_walk::any(s, &jump));
        (self.brk && jumps(|n| matches!(n, Node::Break { .. })))
            || (self.cont && jumps(|n| matches!(n, Node::Continue { .. })))
    }

    fn backwards(&mut self, stmts: &[Node], after: bool) -> bool {
        stmts.iter().rev().fold(after, |a, stmt| self.node(stmt, a))
    }

    /// Code where the name is another variable: its regions count, its reads do not.
    fn hidden(&mut self, code: impl FnOnce(&mut Self) -> bool) {
        let (brk, cont) = (
            replace(&mut self.brk, false),
            replace(&mut self.cont, false),
        );
        code(self);
        (self.brk, self.cont) = (brk, cont);
    }

    /// A loop: `head` is whether a new turn reads the name; a second walk when it does.
    fn turns(&mut self, after: bool, turn: impl Fn(&mut Self, bool) -> bool) -> bool {
        let (brk, cont) = (self.brk, self.cont);
        (self.brk, self.cont) = (after, false);
        let mut head = turn(self, false);
        if head {
            self.cont = true;
            head = turn(self, true);
        }
        (self.brk, self.cont) = (brk, cont);
        head
    }

    fn node(&mut self, node: &Node, after: bool) -> bool {
        match node {
            Node::Lit(Literal::Ident(name), _) => after || name == self.name,
            Node::Assign { name, value, .. } => self.node(value, after && name != self.name),
            Node::Return { value, .. } => {
                value.as_ref().is_some_and(|value| self.node(value, false))
            }
            Node::Break { .. } => self.brk,
            Node::Continue { .. } => self.cont,
            Node::Block { stmts, .. } => self.list(stmts, after),
            Node::Region { body, span } => {
                if after {
                    self.found.regions.insert(span.start());
                }
                self.list(body, after)
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                let then = self.list(then_branch, after);
                let other = else_branch.as_ref();
                let other = other.map_or(after, |branch| self.list(branch, after));
                self.node(cond, then || other)
            }
            Node::Logical {
                op: LogicalOp::And | LogicalOp::Or,
                left,
                right,
                ..
            } => {
                let right = self.node(right, after);
                self.node(left, right || after)
            }
            Node::While { cond, body, .. } => self.turns(after, |walk, head| {
                let body = walk.list(body, head);
                walk.node(cond, body || after)
            }),
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                let head = self.turns(after, |walk, head| {
                    let body = walk.pass(var, body, head);
                    walk.node(end, body || after)
                });
                self.node(start, head)
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                let head = self.turns(after, |walk, head| walk.pass(var, body, head) || after);
                self.node(collection, head)
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                // A bare name may be a variant, so only `_` is sure to take every value.
                let total = arms
                    .iter()
                    .any(|a| a.guard.is_none() && matches!(a.pattern, Pattern::Wildcard));
                let mut any = after && !total;
                for arm in arms {
                    if binds(&arm.pattern, self.name) {
                        self.hidden(|walk| walk.node(&arm.body, false));
                        any |= after || self.jumps(std::slice::from_ref(&arm.body));
                    } else {
                        let body = self.node(&arm.body, after);
                        let guard = arm.guard.as_ref();
                        any |= guard.map_or(body, |guard| self.node(guard, body || after));
                    }
                }
                self.node(scrutinee, any)
            }
            Node::Closure(data, _) => {
                let used = self.list(&data.body, false);
                after || used || data.captures.iter().any(|c| c == self.name)
            }
            _ => {
                let named = match node {
                    Node::Call { callee, .. } => callee.split('.').next() == Some(self.name),
                    Node::CallGrad { wrt, .. } => wrt.iter().any(|w| w == self.name),
                    _ => false,
                };
                let children = node_children_ref(node).into_iter().rev();
                children.fold(after, |a, child| self.node(child, a)) || named
            }
        }
    }

    /// The body of a `for`, in which the loop variable may hide the name.
    fn pass(&mut self, var: &str, body: &[Node], after: bool) -> bool {
        if var != self.name {
            return self.list(body, after);
        }
        self.hidden(|walk| walk.list(body, false));
        false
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
