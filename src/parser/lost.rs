// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Refusals behind the parse: texts of which the tree keeps only a part, or another value
//! than the one that is written. The grammar is not changed here, so `fmt`, `doc` and `lint`,
//! which parse with trivia, read each text as before.
//
// Rust today; the MIND replacement is the check pass of the self-hosted front end.

use std::collections::BTreeSet;

use self::names::{Names, bound};
use crate::ast::{Literal, Module, Node, Span};
use crate::diagnostics::{Diagnostic, Span as DiagnosticSpan};
use crate::eval::closures::node_children_ref;
use crate::parser::forms::Forms;
use crate::type_checker::nerve_walk::for_each_child;

pub(crate) mod brace_end;
pub(crate) mod const_runs;
mod decls;
pub(crate) mod named;
mod names;
mod text;
mod twice;
mod values;
#[cfg(feature = "std-surface")]
pub(crate) use twice::{later as declared_again, of_joined_files};

/// A refusal: the place, the code and what to write.
type Refusal = (Span, &'static str, String);

struct Cx<'a, 'm> {
    src: &'a str,
    names: Names<'m>,
    items: &'m [Node],
    /// The calls that are written with a module.
    qualified: &'m [(Span, String)],
    argument_names: &'m crate::ast::ArgumentNames,
    /// The function or the closure around, for the names that it binds.
    around: Option<&'m Node>,
    in_closure: bool,
    /// The nodes whose value nothing reads (`values`).
    unread: BTreeSet<*const Node>,
    /// Has the file an `if`? The passes about a missing value ask for nothing else.
    ifs: bool,
    found: Vec<Refusal>,
}

impl<'m> Cx<'_, 'm> {
    fn refuse(&mut self, at: Span, code: &'static str, message: impl Into<String>) {
        self.found.push((at, code, message.into()));
    }

    /// Does the function around bind `name`? It is asked only before a refusal.
    fn binds(&self, name: &str) -> bool {
        let Some(around) = self.around else {
            return false;
        };
        let mut names = BTreeSet::new();
        bound(around, &mut names);
        if let Node::FnDef(function, _) = around {
            function
                .params
                .iter()
                .for_each(|p| _ = names.insert(p.name.as_str()));
            function.body.iter().for_each(|n| bound(n, &mut names));
        }
        names.contains(name)
    }

    /// `node` and each node below it.
    fn node(&mut self, node: &'m Node) {
        self.check(node);
        self.declarations(node);
        if self.ifs {
            self.no_value_operands(node, &node_children_ref(node));
        }
        self.values(node);
        twice::parts(node, &mut self.found);
        let outer = (self.around, self.in_closure);
        match node {
            Node::FnDef(..) => (self.around, self.in_closure) = (Some(node), false),
            Node::Closure(..) => {
                (self.around, self.in_closure) = (self.around.or(Some(node)), true);
            }
            _ => {}
        }
        match node {
            Node::FnDef(function, _) => self.list(&function.body, true),
            Node::Closure(closure, _) => self.list(&closure.body, true),
            Node::ImplBlock { methods, .. } => self.list(methods, false),
            _ => {
                for statements in lists(node) {
                    self.list(statements, true);
                }
            }
        }
        match node {
            Node::FnDef(function, _) => function.body.iter().for_each(|n| self.node(n)),
            Node::Closure(closure, _) => closure.body.iter().for_each(|n| self.node(n)),
            Node::ImplBlock { methods, .. } => methods.iter().for_each(|n| self.node(n)),
            // The suffix of a negated literal is judged with its sign.
            Node::Neg { operand, .. } if self.suffixed(operand).is_some() => {}
            _ => for_each_child(node, &mut |n| self.node(n)),
        }
        (self.around, self.in_closure) = outer;
    }
}

/// The statement lists that `node` holds.
fn lists(node: &Node) -> Vec<&[Node]> {
    match node {
        Node::Block { stmts, .. } => vec![stmts],
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let mut both: Vec<&[Node]> = vec![then_branch];
            both.extend(else_branch.as_deref());
            both
        }
        Node::For { body, .. } | Node::ForEach { body, .. } => vec![body],
        #[cfg(feature = "std-surface")]
        Node::While { body, .. } | Node::Region { body, .. } => vec![body],
        _ => Vec::new(),
    }
}

/// Does `node` do nothing but make a value?
fn only_a_value(node: &Node) -> bool {
    matches!(
        node,
        Node::Lit(..)
            | Node::Neg { .. }
            | Node::Not { .. }
            | Node::BitNot { .. }
            | Node::Ref { .. }
            | Node::Paren(..)
            | Node::As { .. }
            | Node::FieldAccess { .. }
            | Node::Binary { .. }
            | Node::Logical { .. }
            | Node::Tuple { .. }
            | Node::ArrayLit { .. }
            | Node::SetLit { .. }
            | Node::MapLit { .. }
    ) || matches!(node, _ if is_bitwise(node))
}

#[cfg(feature = "std-surface")]
fn is_bitwise(node: &Node) -> bool {
    matches!(node, Node::Bitwise { .. })
}

#[cfg(not(feature = "std-surface"))]
fn is_bitwise(_: &Node) -> bool {
    false
}

/// The refusals of a parsed module, in the order of the text.
pub(super) fn refusals(
    module: &Module,
    forms: Forms,
    src: &str,
    file: Option<&str>,
) -> Vec<Diagnostic> {
    let mut found = Vec::new();
    if forms.declares {
        twice::check(&module.items, src, &mut found);
    }
    // The file itself is a list of statements: a value there does nothing.
    let judged = forms.judged || module.items.iter().skip(1).any(only_a_value);
    if !judged && found.is_empty() {
        return Vec::new();
    }
    let mut cx = Cx {
        src,
        names: match forms.judged {
            true => Names::of(&module.items),
            false => Names::default(),
        },
        items: &module.items,
        qualified: &module.spelling.call_qualifiers,
        argument_names: &module.spelling.argument_names,
        around: None,
        in_closure: false,
        unread: BTreeSet::new(),
        ifs: forms.ifs,
        found,
    };
    cx.list(&module.items, false);
    if forms.judged {
        module.items.iter().for_each(|item| cx.node(item));
    }
    cx.found.sort_by_key(|(at, ..)| at.start());
    let found = cx.found.into_iter().map(|(at, code, message)| {
        let at = DiagnosticSpan::from_offsets(src, at.start(), at.end(), file);
        Diagnostic::error("type-check", code, message).with_span(at)
    });
    found.collect()
}
