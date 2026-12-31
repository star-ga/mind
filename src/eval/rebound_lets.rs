// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A name that one function binds more than once does not say which binding a read is of, so the
//! call that such a `let` takes is warned and not refused.

use std::collections::{BTreeMap, BTreeSet};

use super::drops_in;
use crate::ast::{FnDefData, Literal, Node, Pattern};
use crate::type_checker::nerve_walk;

/// Add to `weak` the places of the calls that are the value of such a `let` of `def`. A `let`
/// whose name is read below it in its own list, before a line binds or stores the name again,
/// is read for certain.
pub(super) fn doubted_lets<'a>(def: &'a FnDefData, weak: &mut BTreeSet<(usize, usize)>) {
    let mut bound: BTreeMap<&str, usize> = BTreeMap::new();
    let mut lists: Vec<&'a [Node]> = vec![def.body.as_slice()];
    let mut count = |name: &'a str| *bound.entry(name).or_default() += 1;
    for param in &def.params {
        count(&param.name);
    }
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| {
            bound_names(node, &mut count);
            lists.extend(statement_lists(node));
        });
    }
    for list in lists {
        for (at, stmt) in list.iter().enumerate() {
            let Node::Let { name, value, .. } = stmt else {
                continue;
            };
            let twice = bound.get(name.as_str()).is_some_and(|times| *times > 1);
            if twice && !read_below(&list[at + 1..], name) {
                drops_in(value, true, weak);
            }
        }
    }
}

/// The names that `node` binds in its function.
pub(crate) fn bound_names<'a>(node: &'a Node, f: &mut dyn FnMut(&'a str)) {
    match node {
        Node::Let { name, .. } => f(name),
        Node::For { var, .. } | Node::ForEach { var, .. } => f(var),
        Node::LetTuple { names, .. } => {
            for name in names {
                f(name);
            }
        }
        Node::Match { arms, .. } => {
            for arm in arms {
                pattern_names(&arm.pattern, f);
            }
        }
        Node::Closure(data, _) => {
            for param in &data.params {
                f(&param.name);
            }
        }
        _ => {}
    }
}

fn pattern_names<'a>(pattern: &'a Pattern, f: &mut dyn FnMut(&'a str)) {
    match pattern {
        Pattern::Ident(name) => f(name),
        Pattern::EnumVariant { args: parts, .. } | Pattern::Tuple(parts) => {
            for part in parts {
                pattern_names(part, f);
            }
        }
        Pattern::EnumStruct { fields, .. } => {
            for (_, part) in fields {
                pattern_names(part, f);
            }
        }
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}

/// The statement lists that stand directly in `node`.
fn statement_lists(node: &Node) -> Vec<&[Node]> {
    match node {
        Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => vec![stmts.as_slice()],
        Node::While { body, .. } | Node::For { body, .. } | Node::ForEach { body, .. } => {
            vec![body.as_slice()]
        }
        Node::If {
            then_branch,
            else_branch,
            ..
        } => vec![
            then_branch.as_slice(),
            else_branch.as_deref().unwrap_or_default(),
        ],
        Node::Closure(data, _) => vec![data.body.as_slice()],
        _ => Vec::new(),
    }
}

/// Is `name` read in `rest` before a line there binds it or stores it again?
fn read_below(rest: &[Node], name: &str) -> bool {
    let again = |node: &Node| {
        let mut found = matches!(node, Node::Assign { name: of, .. } if of == name);
        bound_names(node, &mut |of| found |= of == name);
        found
    };
    let read = |node: &Node| match node {
        Node::Lit(Literal::Ident(of), _) => of == name,
        Node::Closure(data, _) => data.captures.iter().any(|of| of == name),
        _ => false,
    };
    for stmt in rest {
        // `x = x + 1` reads the name before it stores it.
        if let Node::Assign {
            name: of, value, ..
        } = stmt
        {
            if of == name && nerve_walk::any(value, &read) {
                return true;
            }
        }
        if nerve_walk::any(stmt, &again) {
            return false;
        }
        if nerve_walk::any(stmt, &read) {
            return true;
        }
    }
    false
}
