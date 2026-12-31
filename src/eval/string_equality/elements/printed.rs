// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The refusal that needs a print: a written text that a function of std stores in a list or a map
//! of numbers, with a `print` of that element (see `certain` for the reads of a record). Only the
//! functions of std count, not a function of the program with such a name.

use std::collections::BTreeMap;

use crate::ast::{Literal, Node, Span};

use super::super::facts::{Decls, Env, Fact};
use super::super::refusals::PRINTED;
use super::written;

/// Is `node` the name `name`?
fn is_the_name(node: &Node, name: &str) -> bool {
    matches!(written(node), Node::Lit(Literal::Ident(n), _) if n == name)
}

/// The whole number that `node` is written as.
fn whole(node: &Node) -> Option<i64> {
    match written(node) {
        Node::Lit(Literal::Int(n), _) => Some(*n),
        _ => None,
    }
}

impl Decls {
    /// Is the call of `callee` a call of std? No function of the program answers its name.
    fn calls_std(&self, callee: &str, env: &Env) -> bool {
        !callee.contains('.') && self.is_opaque(callee, env) && self.project_fn(callee).is_none()
    }

    /// The written place or key of the element of `name` that `node` reads.
    fn element_read(&self, node: &Node, name: &str, env: &Env) -> Option<i64> {
        let (of, at) = match written(node) {
            Node::IndexAccess {
                receiver, index, ..
            } => (&**receiver, &**index),
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if method == "get" && args.len() == 1 => (&**receiver, &args[0]),
            Node::Call { callee, args, .. }
                if args.len() == 2
                    && matches!(callee.as_str(), "vec_get" | "map_get")
                    && self.calls_std(callee, env) =>
            {
                (&args[0], &args[1])
            }
            _ => return None,
        };
        whole(at).filter(|_| is_the_name(of, name))
    }

    /// Is `node` a list or a map with nothing in it?
    pub(super) fn starts_empty(&self, node: &Node, env: &Env) -> bool {
        match written(node) {
            Node::ArrayLit { elements, .. } => elements.is_empty(),
            Node::MapLit { entries, .. } => entries.is_empty(),
            Node::Call { callee, args, .. } => {
                matches!(callee.as_str(), "vec_new" | "map_new")
                    && args.is_empty()
                    && self.calls_std(callee, env)
            }
            _ => false,
        }
    }

    /// The value that the statement `stmt` adds to the list `name`, or puts at a written key of
    /// the map `name` (`map`); `None` for each other statement.
    fn added<'a>(
        &self,
        stmt: &'a Node,
        name: &str,
        map: bool,
        env: &Env,
    ) -> Option<(Option<i64>, &'a Node)> {
        let call = match stmt {
            Node::Assign {
                name: bound, value, ..
            } if bound == name => written(value),
            _ => stmt,
        };
        let parts: Vec<&Node> = match call {
            Node::MethodCall {
                receiver,
                method,
                args,
                ..
            } if is_the_name(receiver, name) => match (method.as_str(), map) {
                ("push", false) | ("insert", true) => args.iter().collect(),
                _ => return None,
            },
            Node::Call { callee, args, .. } if self.calls_std(callee, env) => {
                let first = args.first().filter(|first| is_the_name(first, name))?;
                match (callee.as_str(), map) {
                    ("vec_push", false) | ("map_insert", true) => {
                        args.iter().filter(|a| !std::ptr::eq(*a, first)).collect()
                    }
                    _ => return None,
                }
            }
            _ => return None,
        };
        match (&parts[..], map) {
            ([value], false) => Some((None, *value)),
            ([key, value], true) => Some((Some(whole(key)?), *value)),
            _ => None,
        }
    }

    /// Refuse a written text that the next statements add to a list or a map of numbers that
    /// begins empty, where one of them prints that element: the print writes the address of the
    /// text. The judgement ends at the first statement that is neither.
    pub(super) fn judge_prints(
        &self,
        declared: &Fact,
        name: &str,
        value: &Node,
        next: &[Node],
        env: &Env,
    ) {
        let (element, map) = match declared {
            Fact::Elems(element, _) | Fact::Vec(element) => (element, false),
            Fact::Map(element, _) => (element, true),
            _ => return,
        };
        if !element.is_number() || !self.starts_empty(value, env) {
            return;
        }
        // The places or keys that hold a text, with the place where that text is written.
        let mut texts: BTreeMap<i64, Span> = BTreeMap::new();
        let mut length = 0;
        for stmt in next {
            if let Node::Print { args, .. } = stmt {
                for arg in args {
                    let read = self.element_read(arg, name, env);
                    if let Some(span) = read.and_then(|at| texts.get(&at)) {
                        let text = format!("a number in this collection, and this is {PRINTED}");
                        self.misplace(Some((text, false)), *span);
                    } else if !matches!(written(arg), Node::Lit(..)) {
                        return;
                    }
                }
                continue;
            }
            let Some((key, stored)) = self.added(stmt, name, map, env) else {
                return;
            };
            let at = key.unwrap_or(length);
            length += 1;
            match written(stored) {
                Node::Lit(Literal::Str(_), span) => texts.insert(at, *span),
                Node::Lit(Literal::Int(_), _) => texts.remove(&at),
                _ => return,
            };
        }
    }
}
