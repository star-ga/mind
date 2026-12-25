// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Refuse the call of a closure name that is bound again (#267 Phase 1, S-01).
//!
//! The direct-call rewrite in `closures.rs` turns every later `f(args)` into
//! `__cl_N(f, args)` by NAME. Where `f` names something else (a `let`, a tuple
//! `let`, a loop variable, a match binding or an assignment), that value would be
//! passed as the closure environment, which is not what the program says. So a
//! call where such a binding is in force is refused. A second binding with no
//! call in its scope has one meaning and is accepted, and so is a call written
//! with a module: it is never a call of a closure.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Node, Pattern, Span};
use crate::diagnostics::{Diagnostic, Severity, Span as DiagSpan};

use super::calls::Written;
use super::node_children::extend_children_ref;

/// The second bindings of closure names that are in force at one place of a fn body.
#[derive(Default)]
pub(super) struct Rebinds {
    /// Bound by a `let`, a loop variable or a pattern; the innermost scope is last.
    scoped: Vec<(String, Span)>,
    /// Assigned: in force from there to the end of the fn.
    assigned: BTreeMap<String, Span>,
    /// Names with an error already, so one name gives one error.
    reported: BTreeSet<String>,
}

impl Rebinds {
    /// `let name = |..| ..` in the fn body: the name is a closure again.
    pub(super) fn closure_bound(&mut self, name: &str) {
        self.scoped.retain(|(n, _)| n != name);
        self.assigned.remove(name);
    }

    /// The first call in `stmt`, a statement of the fn body, of a name of
    /// `closure_fns` whose second binding is in force there: the name and the
    /// place of that binding.
    pub(super) fn first_call(
        &mut self,
        stmt: &Node,
        closure_fns: &BTreeMap<String, String>,
        written: &Written,
    ) -> Option<(String, Span)> {
        let mut walk = Walk {
            rebinds: self,
            closure_fns,
            written,
            hit: None,
        };
        walk.node(stmt);
        walk.hit
    }
}

/// One walk over a statement in evaluation order.
struct Walk<'a> {
    rebinds: &'a mut Rebinds,
    closure_fns: &'a BTreeMap<String, String>,
    written: &'a Written,
    hit: Option<(String, Span)>,
}

impl Walk<'_> {
    fn seq(&mut self, nodes: &[Node]) {
        nodes.iter().for_each(|n| self.node(n));
    }

    fn bind(&mut self, name: &str, span: Span) {
        if self.closure_fns.contains_key(name) {
            self.rebinds.scoped.push((name.to_string(), span));
        }
    }

    /// The bindings that `body` makes end with it.
    fn scope(&mut self, body: impl FnOnce(&mut Self)) {
        let mark = self.rebinds.scoped.len();
        body(self);
        self.rebinds.scoped.truncate(mark);
    }

    /// An assignment in a loop is in force in the whole loop from its second turn on.
    fn repeated(&mut self, mut turn: impl FnMut(&mut Self)) {
        loop {
            let before = self.rebinds.assigned.len();
            turn(self);
            if self.rebinds.assigned.len() == before {
                return;
            }
        }
    }

    fn call(&mut self, callee: &str, at: Span) {
        if self.written.contains(&at) {
            return;
        }
        let mut scoped = self.rebinds.scoped.iter().rev();
        let scoped = scoped.find(|(n, _)| n == callee).map(|(_, s)| s);
        let Some(&span) = scoped.or_else(|| self.rebinds.assigned.get(callee)) else {
            return;
        };
        if self.rebinds.reported.insert(callee.to_string()) && self.hit.is_none() {
            self.hit = Some((callee.to_string(), span));
        }
    }

    fn node(&mut self, node: &Node) {
        match node {
            Node::Let {
                name, value, span, ..
            } => {
                self.node(value);
                self.bind(name, *span);
            }
            Node::LetTuple {
                names, value, span, ..
            } => {
                self.node(value);
                names.iter().for_each(|n| self.bind(n, *span));
            }
            Node::Assign { name, value, span } => {
                self.node(value);
                let inner = self.rebinds.scoped.iter().any(|(n, _)| n == name);
                if !inner && self.closure_fns.contains_key(name) {
                    self.rebinds.assigned.entry(name.clone()).or_insert(*span);
                }
            }
            Node::For {
                var,
                start,
                end,
                body,
                span,
                ..
            } => {
                self.node(start);
                self.node(end);
                self.repeated(|w| {
                    w.scope(|w| {
                        w.bind(var, *span);
                        w.seq(body);
                    })
                });
            }
            Node::ForEach {
                var,
                collection,
                body,
                span,
            } => {
                self.node(collection);
                self.repeated(|w| {
                    w.scope(|w| {
                        w.bind(var, *span);
                        w.seq(body);
                    })
                });
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => self.repeated(|w| {
                w.node(cond);
                w.scope(|w| w.seq(body));
            }),
            // shortcut: an assignment in the first branch counts in the second one too.
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                self.scope(|w| w.seq(then_branch));
                self.scope(|w| w.seq(else_branch.as_deref().unwrap_or_default()));
            }
            Node::Match {
                scrutinee,
                arms,
                span,
            } => {
                self.node(scrutinee);
                for arm in arms {
                    self.scope(|w| {
                        w.bind_pattern(&arm.pattern, *span);
                        arm.guard.iter().for_each(|g| w.node(g));
                        w.node(&arm.body);
                    });
                }
            }
            Node::Block { stmts, .. } => self.scope(|w| w.seq(stmts)),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.scope(|w| w.seq(body)),
            _ => {
                let mut children = Vec::new();
                extend_children_ref(node, &mut children);
                children.into_iter().for_each(|c| self.node(c));
                if let Node::Call { callee, span, .. } = node {
                    self.call(callee, *span);
                }
            }
        }
    }

    fn bind_pattern(&mut self, pattern: &Pattern, span: Span) {
        match pattern {
            Pattern::Ident(name) => self.bind(name, span),
            Pattern::Wildcard | Pattern::Literal(_) => {}
            Pattern::EnumVariant { args, .. } => {
                args.iter().for_each(|p| self.bind_pattern(p, span))
            }
            Pattern::Tuple(subs) => subs.iter().for_each(|p| self.bind_pattern(p, span)),
            Pattern::EnumStruct { fields, .. } => {
                fields.iter().for_each(|(_, p)| self.bind_pattern(p, span))
            }
        }
    }
}

const AGAIN: &str = "is bound again here and is called after that (#267 Phase 1)";

/// Is each of `diags` a report of [`rebind_diag`]? The type check still reads such a module.
pub(crate) fn only_rebinds(diags: &[Diagnostic]) -> bool {
    diags.iter().all(|d| d.message.ends_with(AGAIN))
}

/// One fault has one report: a rebind goes when a report of the type check names that closure,
/// for that one stands at the place that the program has to change.
pub(crate) fn one_report(mut closures: Vec<Diagnostic>, types: Vec<Diagnostic>) -> Vec<Diagnostic> {
    closures.retain(|d| {
        let name = d.message.split('`').nth(1).unwrap_or_default();
        let named = format!("`{name}`");
        let told = |t: &Diagnostic| t.severity == Severity::Error && t.message.contains(&named);
        !d.message.ends_with(AGAIN) || !types.iter().any(told)
    });
    closures.extend(types);
    closures
}

/// E2600 for a call of the closure-bound `name` after its later binding at `span`.
pub(super) fn rebind_diag(source: &str, file: Option<&str>, name: &str, span: Span) -> Diagnostic {
    let dspan = DiagSpan::from_offsets(source, span.start(), span.end(), file);
    Diagnostic::error(
        "closure",
        "E2600",
        format!("`{name}` is bound to a closure, {AGAIN}"),
    )
    .with_span(dspan)
    .with_help(
        "Phase 1 applies a closure by its binding name, so the name cannot be called \
         where it is bound again (by `let`, assignment, a loop variable or a match \
         pattern). Use a different name for the new value.",
    )
}
