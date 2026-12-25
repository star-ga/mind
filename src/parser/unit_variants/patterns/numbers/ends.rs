// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Does a form give a value? A `match` whose arms print, assign or end in `;` gives none, also
//! where it is the last form of a function that has a result.

use std::collections::BTreeMap;

use crate::ast::{FnDefData, MatchArm, Node, Span, ends_in_semicolon};
use crate::eval::closures::node_children_ref;

/// How a form ends. Branches join by `max`: one with a value decides.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum End {
    /// `return`, `break` and `continue` do not come to the end.
    Never,
    Nothing,
    Value,
}

/// What the ends of the forms of one file depend on.
pub(super) struct Ends<'e> {
    /// `SourceSpelling::semicolon_braces`.
    braces: &'e [Span],
    /// The functions by name, with their place.
    fns: BTreeMap<&'e str, Vec<(&'e FnDefData, Span)>>,
}

impl<'e> Ends<'e> {
    pub(super) fn of(items: &'e [Node], braces: &'e [Span]) -> Self {
        let mut ends = Ends {
            braces,
            fns: BTreeMap::new(),
        };
        ends.read(items);
        ends
    }

    fn read(&mut self, items: &'e [Node]) {
        for item in items {
            match item {
                Node::FnDef(f, span) => self.fns.entry(&f.name).or_default().push((f, *span)),
                Node::Block { stmts, .. } => self.read(stmts),
                _ => {}
            }
        }
    }

    /// The end of a `match` with these arms.
    pub(super) fn arms(&self, arms: &'e [MatchArm]) -> End {
        self.join(arms, &mut Vec::new())
    }

    fn join(&self, arms: &'e [MatchArm], calls: &mut Vec<&'e str>) -> End {
        let ends = arms.iter().map(|arm| self.node(&arm.body, calls));
        ends.max().unwrap_or(End::Value)
    }

    fn list(&self, statements: &'e [Node], form: Span, calls: &mut Vec<&'e str>) -> End {
        let Some(last) = statements.last() else {
            return End::Nothing;
        };
        match self.node(last, calls) {
            End::Value if ends_in_semicolon(self.braces, last, form) => End::Nothing,
            end => end,
        }
    }

    /// `calls` are the functions around `node`: one that calls itself is read once.
    fn node(&self, node: &'e Node, calls: &mut Vec<&'e str>) -> End {
        match node {
            Node::Return { .. } => End::Never,
            #[cfg(feature = "std-surface")]
            Node::Break { .. } | Node::Continue { .. } => End::Never,
            #[cfg(feature = "std-surface")]
            Node::While { .. } => End::Nothing,
            #[cfg(feature = "std-surface")]
            Node::Region { body, span } => self.list(body, *span, calls),
            Node::Print { .. }
            | Node::Assert { .. }
            | Node::Let { .. }
            | Node::LetTuple { .. }
            | Node::Const { .. }
            | Node::Assign { .. }
            | Node::FieldAssign { .. }
            | Node::IndexAssign { .. }
            | Node::For { .. }
            | Node::ForEach { .. } => End::Nothing,
            Node::Paren(inner, _) => self.node(inner, calls),
            // Braces with one statement in them read as a set.
            Node::SetLit { elements, .. } if elements.len() == 1 => self.node(&elements[0], calls),
            Node::Block { stmts, span } => self.list(stmts, *span, calls),
            Node::If {
                then_branch,
                else_branch: Some(other),
                span,
                ..
            } => {
                let then = self.list(then_branch, *span, calls);
                then.max(self.list(other, *span, calls))
            }
            Node::If { .. } => End::Nothing,
            Node::Match { arms, .. } => self.join(arms, calls),
            Node::Call { callee, .. } => self.call(callee, calls),
            _ => End::Value,
        }
    }

    /// A call of a function of another file is taken to give a value.
    fn call(&self, callee: &str, calls: &mut Vec<&'e str>) -> End {
        let Some((name, defs)) = self.fns.get_key_value(callee) else {
            let prints = matches!(callee, "print" | "println" | "eprint" | "eprintln");
            return if prints { End::Nothing } else { End::Value };
        };
        if calls.contains(name) {
            return End::Nothing;
        }
        calls.push(name);
        let gives = defs.iter().any(|(f, span)| match &f.ret_type {
            Some(_) => !super::is_unit(&f.ret_type),
            None => f.body.iter().any(returns) || self.list(&f.body, *span, calls) == End::Value,
        });
        calls.pop();
        if gives { End::Value } else { End::Nothing }
    }
}

/// Is there a `return` with a value in `node`?
fn returns(node: &Node) -> bool {
    matches!(node, Node::Return { value: Some(_), .. })
        || node_children_ref(node).into_iter().any(returns)
}
