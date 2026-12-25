// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The names of a function that nothing can read once a region ended: the region may give
//! them what it makes.

use std::collections::BTreeSet;

use super::{CODE, Escape, region_escape};
use crate::ast::{Literal, Node};
use crate::diagnostics::{Severity, VALUE_CHANGE_CODE};
use crate::type_checker::nerve_walk::{any, for_each_child};
use crate::type_checker::{Pretty, diag_from_span};

/// Check every `region { }` inside `node` and append one diagnostic per escaping region.
pub(in crate::type_checker) fn check(
    node: &Node,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    check_in(node, &[], src, file, errs);
}

/// `function`: the statements of the function around `node`, empty outside one.
fn check_in<'a>(
    node: &'a Node,
    function: &'a [Node],
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let function = match node {
        Node::FnDef(fd, _) => fd.body.as_slice(),
        _ => function,
    };
    if let Node::Region { body, span } = node {
        let later = |name: &str| after(function, node, body, name);
        match region_escape(body, unread(function, node), &later) {
            Some(Escape::Refused(msg)) => {
                errs.push(diag_from_span(src, file, msg.to_string(), *span, CODE));
            }
            Some(Escape::Unseen) => {
                let text = "an address made in this region is assigned to a name from outside, and \
                            it is not seen that the name is assigned again before it is read; the \
                            memory is freed at the end of the region";
                let warning = diag_from_span(src, file, text.to_string(), *span, VALUE_CHANGE_CODE);
                errs.push(Pretty {
                    severity: Severity::Warning,
                    ..warning
                });
            }
            None => {}
        }
    }
    for_each_child(node, &mut |c| check_in(c, function, src, file, errs));
}

/// Does the function read `name` once `region`, whose statements are `body`, gave it an address?
pub(super) enum After {
    Never,
    Reads,
    /// In a branch, in the next turn of a loop or through a closure: perhaps.
    Unseen,
}

fn after(function: &[Node], region: &Node, body: &[Node], name: &str) -> After {
    let holds = |n: &Node| std::ptr::eq(n, region);
    let own = |n: &Node| matches!(n, Node::Let { name: of, .. } if of == name);
    let reads = |n: &Node| any(n, &|part: &Node| is_name(part, name));
    // Such a statement ends the use of the address.
    let assigns = |s: &Node| {
        let (Node::Let {
            name: of, value, ..
        }
        | Node::Assign {
            name: of, value, ..
        }) = s
        else {
            return false;
        };
        of == name && !reads(value)
    };
    let at = function.iter().position(|s| any(s, &holds));
    // Another function can read a name that this one does not declare.
    let Some(at) = at.filter(|_| function.iter().any(|s| any(s, &own))) else {
        return After::Reads;
    };
    if function
        .iter()
        .any(|s| any(s, &|n: &Node| matches!(n, Node::Closure(..))))
    {
        return After::Unseen;
    }
    let repeats = |n: &Node| loops(n) && any(n, &holds);
    if any(&function[at], &repeats) {
        let first = body
            .iter()
            .find(|s| reads(s) || any(s, &|n: &Node| assigned(n, name)));
        if read_after(&function[at], name, region, &mut true) || !first.is_some_and(assigns) {
            return After::Unseen;
        }
    } else if read_after(&function[at], name, region, &mut false) {
        return After::Unseen;
    }
    let ways = |n: &Node| loops(n) || matches!(n, Node::If { .. } | Node::Match { .. });
    match function[at + 1..].iter().find(|s| assigns(s) || reads(s)) {
        Some(s) if assigns(s) => After::Never,
        Some(s) if any(s, &ways) => After::Unseen,
        Some(_) => After::Reads,
        None => After::Never,
    }
}

fn loops(node: &Node) -> bool {
    matches!(
        node,
        Node::While { .. } | Node::For { .. } | Node::ForEach { .. }
    )
}

fn assigned(node: &Node, name: &str) -> bool {
    matches!(node, Node::Assign { name: of, .. } if of == name)
}

/// The names that the function declares before `region`, in its own statements, and that no
/// code can read after it. None for a region in a loop or in a function with a closure.
/// Such a name is used only as the record of a field, so it has no other name and no call
/// is given it.
pub(super) fn unread(function: &[Node], region: &Node) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    let holds = |n: &Node| std::ptr::eq(n, region);
    let Some(at) = function.iter().position(|s| any(s, &holds)) else {
        return names;
    };
    let closure = |n: &Node| matches!(n, Node::Closure(..));
    let repeats = |n: &Node| loops(n) && any(n, &holds);
    if function.iter().any(|s| any(s, &closure)) || any(&function[at], &repeats) {
        return names;
    }
    for statement in &function[..at] {
        let Node::Let { name, .. } = statement else {
            continue;
        };
        let mut passed = false;
        if function.iter().all(|s| only_record(s, name))
            && !function
                .iter()
                .any(|s| read_after(s, name, region, &mut passed))
        {
            names.insert(name.clone());
        }
    }
    names
}

/// `true` when `node` uses `name` in no way but as the record of a field.
fn only_record(node: &Node, name: &str) -> bool {
    match node {
        Node::Lit(Literal::Ident(n), _) => n != name,
        Node::FieldAccess { receiver, .. } if is_name(receiver, name) => true,
        Node::FieldAssign {
            receiver, value, ..
        } if is_name(receiver, name) => only_record(value, name),
        _ => {
            let mut all = true;
            for_each_child(node, &mut |c| all = all && only_record(c, name));
            all
        }
    }
}

/// `true` when `name` stands in `node` behind `region`, in the order of the text; `passed`
/// says that the walk is behind it. The region itself is not walked.
fn read_after(node: &Node, name: &str, region: &Node, passed: &mut bool) -> bool {
    if std::ptr::eq(node, region) {
        *passed = true;
        return false;
    }
    if *passed && is_name(node, name) {
        return true;
    }
    let mut found = false;
    for_each_child(node, &mut |c| {
        found = found || read_after(c, name, region, passed);
    });
    found
}

fn is_name(node: &Node, name: &str) -> bool {
    matches!(node, Node::Lit(Literal::Ident(n), _) if n == name)
}
