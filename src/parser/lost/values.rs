// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusals of values: names of arguments that say another order, an `if` with no value,
//! `?` in a closure, and a call in the place of `op=`, which is read two times.

use super::{Cx, Node, Span, lists};
use crate::ast::TypeAnn;

/// An `if` that has no value: some condition leads to no branch.
fn no_value(node: &Node) -> bool {
    match node {
        Node::If { else_branch, .. } => match else_branch.as_deref() {
            None => true,
            Some([inner @ Node::If { .. }]) => no_value(inner),
            Some(_) => false,
        },
        Node::Paren(inner, _) => no_value(inner),
        _ => false,
    }
}

/// Is the last statement of a list of `node` the value of `node`? A loop and an `if` without
/// `else` have none.
fn tail_is_value(node: &Node) -> bool {
    match node {
        Node::Block { .. } => true,
        Node::If { else_branch, .. } => else_branch.is_some(),
        #[cfg(feature = "std-surface")]
        Node::Region { .. } => true,
        _ => false,
    }
}

/// Does each way through `node` end in a store, so that there is no value to read?
fn only_stores(node: &Node) -> bool {
    let last = |stmts: &[Node]| stmts.last().is_some_and(only_stores);
    match node {
        Node::Paren(inner, _) => only_stores(inner),
        Node::Block { stmts, .. } => last(stmts),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => last(then_branch) && else_branch.as_deref().is_none_or(last),
        Node::Match { arms, .. } => arms.iter().all(|arm| only_stores(&arm.body)),
        Node::Assign { .. } | Node::IndexAssign { .. } | Node::FieldAssign { .. } => true,
        _ => false,
    }
}

impl<'m> Cx<'_, 'm> {
    /// Note the nodes right below `node` whose value nothing reads. A node is noted before it
    /// is visited. The last statement of a function or a closure can be its result.
    fn mark_unread(&mut self, node: &'m Node) {
        let unread = self.unread.contains(&(node as *const _));
        let mut found: Vec<&Node> = Vec::new();
        match node {
            Node::Paren(inner, _) if unread => found.push(inner),
            Node::Match { arms, .. } if unread => found.extend(arms.iter().map(|arm| &arm.body)),
            Node::FnDef(function, _) => {
                let (tail, before) = match function.body.split_last() {
                    Some((tail, before)) => (Some(tail), before),
                    None => (None, &function.body[..]),
                };
                found.extend(before);
                let no_result = function.ret_type.is_none();
                found.extend(tail.filter(|tail| no_result && only_stores(tail)));
            }
            Node::Closure(closure, _) => {
                found.extend(closure.body.iter().rev().skip(1));
            }
            _ => {
                let read = usize::from(!unread && tail_is_value(node));
                for statements in lists(node) {
                    found.extend(statements.iter().rev().skip(read));
                }
            }
        }
        self.unread.extend(found.into_iter().map(|n| n as *const _));
    }

    pub(super) fn values(&mut self, node: &'m Node) {
        match node {
            Node::Call { callee, args, .. } => self.named(callee, args),
            Node::Try { span, .. } if self.in_closure => {
                let message = "`?` cannot stand in a closure: take the value apart with `match`";
                self.refuse(*span, "E1105", message);
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                span,
            } => self.place(&[receiver, index], value, *span),
            Node::FieldAssign {
                receiver,
                value,
                span,
                ..
            } => self.place(&[receiver], value, *span),
            _ => {}
        }
    }

    /// `if` without `else` stands as a statement only.
    pub(super) fn no_value_operands(&mut self, node: &'m Node, children: &[&'m Node]) {
        self.mark_unread(node);
        // Parentheses whose value nothing reads are the statement that stands in them.
        let unread = matches!(node, Node::Paren(..)) && self.unread.contains(&(node as *const _));
        if unread || !children.iter().any(|child| no_value(child)) {
            return;
        }
        let unit = |ann: &Option<TypeAnn>| match ann {
            Some(TypeAnn::Tuple { elements }) => elements.is_empty(),
            Some(TypeAnn::Named(name)) => name == "unit",
            _ => false,
        };
        // Braces with one `if` in them read as a set, and as statements they run it.
        let braces = matches!(
            node,
            Node::Block { .. } | Node::SetLit { .. } | Node::MapLit { .. }
        );
        let thrown = matches!(node, Node::Let { name, ann, .. } if name == "_" || unit(ann));
        if braces || thrown {
            return;
        }
        let statements: Vec<*const Node> = lists(node)
            .into_iter()
            .flatten()
            .chain(match node {
                Node::Match { arms, .. } => arms.iter().map(|a| &a.body).collect(),
                _ => Vec::new(),
            })
            .map(std::ptr::from_ref)
            .collect();
        for &child in children {
            let text = &self.src[child.span().start()..];
            let written = text.starts_with("if") || text.starts_with('(');
            let stands = statements.contains(&std::ptr::from_ref::<Node>(child));
            if written && no_value(child) && !stands {
                let message = "an `if` without `else` has no value: write an `else` branch";
                self.refuse(child.span(), "E2001", message);
            }
        }
    }

    /// `name = value` as an argument is read as `value` at its place, so the name has to be
    /// the name of the parameter there. A function of another file is not judged.
    fn named(&mut self, callee: &str, args: &[Node]) {
        let Some(&Some(function)) = self.names.fns.get(callee) else {
            return;
        };
        for (i, arg) in args.iter().enumerate() {
            let before = self.src[..arg.span().start()].trim_end();
            let Some(before) = before.strip_suffix('=') else {
                continue;
            };
            if before.ends_with(['=', '!', '<', '>']) {
                continue;
            }
            let word = before.trim_end();
            let at = word
                .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .map_or(0, |n| n + 1);
            let written = &word[at..];
            let Some(param) = function.params.get(i) else {
                continue;
            };
            if param.name != written && !self.binds(callee) {
                let message = format!(
                    "the argument named `{written}` stands where `{}` is taken: a call gives \
                     its values in the order of the parameters, so write them in that order",
                    param.name
                );
                self.refuse(arg.span(), "E1107", message);
            }
        }
    }

    /// `p op= e` is read as `p = p op e`, so the parts of `p` run two times.
    fn place(&mut self, parts: &[&'m Node], value: &Node, at: Span) {
        let left = match value {
            Node::Binary { left, .. } => left,
            #[cfg(feature = "std-surface")]
            Node::Bitwise { left, .. } => left,
            _ => return,
        };
        // Only the copy of the place begins where the statement begins.
        if left.span().start() != at.start() {
            return;
        }
        if parts.iter().any(|p| self.names.alters(p)) {
            let message = "the place of `op=` is read and then written, and this call, which \
                           changes something, would run two times: keep its result first, \
                           `let i = ..;`, and write `a[i] op= v`";
            self.refuse(at, "E2001", message);
        }
    }
}
