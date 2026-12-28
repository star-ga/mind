// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the names and the elements hold at the end of a block and after the ways of an `if`, a
//! `match` or a loop. A value is an address for sure only when each way makes it one.

use std::collections::{BTreeMap, BTreeSet};

use super::Flow;
use super::facts::{Kind, name_of};
use super::names::Changes;
use super::sums::literal;
use super::values::Val;
use crate::ast::{BinOp, Literal, MatchArm, Node, Span};
use crate::type_checker::nerve_walk;

/// Can the function leave, or a loop go on, from inside of `node`?
pub(super) fn may_leave(node: &Node) -> bool {
    let mut leaves = false;
    nerve_walk::walk(node, &mut |part| {
        leaves |= matches!(
            part,
            Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } | Node::Try { .. }
        );
    });
    leaves
}

/// The elements that got a number with a text (`None`: at an index that is not written), where
/// the text stands, and whether it is there on each way.
pub(super) type Marks<'a> = BTreeMap<(&'a str, Option<i64>), (Span, bool)>;

/// What one way leaves in the names that it changed, and in the elements.
struct Way<'a> {
    names: Changes<'a>,
    marks: Marks<'a>,
}

impl<'a> Flow<'a> {
    pub(super) fn stmts(&mut self, stmts: &'a [Node]) -> Val<'a> {
        let mark = self.names.len();
        let outer = (!self.texted.is_empty()).then(|| self.texted.clone());
        let asides = self.asides;
        let mut last = Val::Other;
        for stmt in stmts {
            last = self.expr(stmt);
            if let Node::Return { .. } | Node::Break { .. } | Node::Continue { .. } = stmt {
                break;
            }
            // Behind a way out, the rest of the list is one way.
            if may_leave(stmt) {
                self.asides = asides + 1;
            }
        }
        self.asides = asides;
        // The names of this block end here: the marks of a name that one of them hid come back.
        if self.names.len() > mark {
            let own = |name: &str| self.names.is_bound_after(mark, name);
            self.texted.retain(|(array, _), _| !own(array));
            let hidden = outer.into_iter().flatten();
            self.texted
                .extend(hidden.filter(|((array, _), _)| own(array)));
        }
        self.names.truncate(mark);
        last
    }

    /// Run one way, and give what it leaves. The names are then again what they were before it.
    fn way(
        &mut self,
        from: &Marks<'a>,
        run: impl FnOnce(&mut Self) -> Val<'a>,
    ) -> (Way<'a>, Val<'a>) {
        let start = self.names.start_way();
        self.texted = from.clone();
        self.asides += 1;
        let val = run(self);
        self.asides -= 1;
        let names = self.names.end_way(&start);
        let marks = std::mem::take(&mut self.texted);
        (Way { names, marks }, val)
    }

    /// The names and elements after one of the `ways` that start at `from`.
    fn join(&mut self, from: Marks<'a>, ways: &[Way<'a>]) {
        if ways.is_empty() {
            self.texted = from;
            return;
        }
        // A name that no way changes has one value on all of them.
        let changed = ways.iter().flat_map(|way| way.names.keys().copied());
        for at in changed.collect::<BTreeSet<_>>() {
            let mut each = ways
                .iter()
                .filter_map(|way| self.names.after(&way.names, at));
            let Some(first) = each.next() else {
                continue;
            };
            let (mut val, mut written, mut one) = (first.val.clone(), first.written, true);
            for way in each {
                one &= way.val == first.val;
                val = val.merge(way.val.clone());
                written = written.filter(|n| way.written == Some(*n));
            }
            let Some(slot) = self.names.change_at(at) else {
                continue;
            };
            slot.written = written;
            // Ways that disagree say nothing, except of an address.
            slot.val = match val {
                val if one => val,
                val @ (Val::Address(..) | Val::Maybe(_) | Val::Summed(_) | Val::Made(..)) => val,
                _ => Val::Other,
            };
        }
        let mut marks = Marks::new();
        for (element, (at, _)) in ways.iter().flat_map(|way| &way.marks) {
            let sure = ways
                .iter()
                .all(|way| way.marks.get(element).is_some_and(|mark| mark.1));
            marks.entry(*element).or_insert((*at, sure));
        }
        self.texted = marks;
    }

    /// Code that may not run.
    fn aside(&mut self, run: impl FnOnce(&mut Self) -> Val<'a>) {
        let from = self.texted.clone();
        let (after, _) = self.way(&from, run);
        let before = Way {
            names: Changes::new(),
            marks: from.clone(),
        };
        self.join(from, &[before, after]);
    }

    pub(super) fn branches(&mut self, then: &'a [Node], other: &'a [Node]) -> Val<'a> {
        let from = self.texted.clone();
        let (first, value) = self.way(&from, |flow| flow.stmts(then));
        let (second, else_value) = self.way(&from, |flow| flow.stmts(other));
        self.join(from, &[first, second]);
        value.merge(else_value)
    }

    pub(super) fn match_arms(&mut self, arms: &'a [MatchArm]) -> Val<'a> {
        let from = self.texted.clone();
        let mut ways = Vec::with_capacity(arms.len());
        let mut value: Option<Val<'a>> = None;
        for arm in arms {
            let (way, val) = self.way(&from, |flow| {
                flow.bind_pattern(&arm.pattern);
                arm.guard.iter().for_each(|guard| drop(flow.expr(guard)));
                flow.expr(&arm.body)
            });
            ways.push(way);
            value = Some(match value {
                Some(value) => value.merge(val),
                None => val,
            });
        }
        self.join(from, &ways);
        value.unwrap_or(Val::Other)
    }

    /// The body of a loop. It runs when `sure`; else the loop may pass it by.
    pub(super) fn loop_body(&mut self, var: &'a str, body: &'a [Node], sure: bool) -> Val<'a> {
        let run = |flow: &mut Self| {
            flow.bind(var, Kind::Open, Val::Other);
            flow.stmts(body)
        };
        if sure {
            let mark = self.names.len();
            run(self);
            self.names.truncate(mark);
        } else {
            self.aside(run);
        }
        Val::Other
    }

    /// Does the body of `while cond` run for sure: `true`, or an address that is compared with 0?
    pub(super) fn turns(&self, cond: &Node) -> bool {
        match cond {
            Node::Paren(inner, _) => self.turns(inner),
            Node::Lit(Literal::Int(n), _) => *n != 0,
            Node::Binary {
                op: BinOp::Gt | BinOp::Ne,
                left,
                right,
                ..
            } => {
                let slot = name_of(left).and_then(|name| self.names.get(name));
                literal(right) == Some(0)
                    && slot.is_some_and(|slot| {
                        matches!(
                            slot.val,
                            Val::Address(..) | Val::Params(_) | Val::Made(_, true)
                        )
                    })
            }
            _ => false,
        }
    }
}
