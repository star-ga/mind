// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that a value goes through.
//!
//! `let t = s;` and `let t = (s, 1);` hand the value of `s` on, and so do the arm `x` of `match s`
//! and the last line of a block, a region, an `if` or a `match`. A new name of that spelling
//! hides the old one.

use super::bare;
use crate::ast::{Literal, Node, Pattern};

/// The names that hold the value, and the parts that do: `t.0` of a tuple, `o.Some` of a payload.
pub(super) type Names = Vec<String>;

/// The variants of the prelude with a payload.
pub(super) const PAYLOADS: [&str; 3] = ["Some", "Ok", "Err"];

/// `let t = (s, s);` line for line doubles the parts: behind so many no more are followed.
const MANY: usize = 256;

/// Were there more names than are followed?
pub(super) fn too_many(names: &[String]) -> bool {
    names.len() >= MANY
}

/// The way of a value from what gives it, beside the names that hold it already.
#[derive(Clone, Copy)]
pub(super) struct Flow<'f> {
    pub(super) source: &'f dyn Fn(&Node) -> bool,
}

/// Only the names give it.
pub(super) const NAMED: Flow<'static> = Flow { source: &|_| false };

/// `t` and the part `0` of it are `t.0`.
fn join(name: &str, part: &str) -> String {
    match part {
        "" => name.to_string(),
        part => format!("{name}.{part}"),
    }
}

/// `s`, or `t.0.1` for a part of a part.
fn path(node: &Node) -> Option<String> {
    match bare(node) {
        Node::Lit(Literal::Ident(name), _) => Some(name.clone()),
        Node::FieldAccess {
            receiver, field, ..
        } => Some(join(&path(receiver)?, field)),
        _ => None,
    }
}

/// The parts `held` of a tuple or a payload, below its part `at`.
fn below(held: &[String], at: &str) -> Names {
    let parts = held.iter().filter_map(|part| {
        let (first, rest) = part.split_once('.').unwrap_or((part, ""));
        (first == at).then(|| rest.to_string())
    });
    parts.collect()
}

/// A new `name` hides the old one.
pub(super) fn hide(names: &mut Names, name: &str) {
    names.retain(|held| held.split('.').next() != Some(name));
}

/// The names behind `pattern`, whose value holds the parts `held`.
pub(super) fn in_arm(names: &[String], held: &[String], pattern: &Pattern) -> Names {
    let mut names = names.to_vec();
    match pattern {
        Pattern::Ident(name) => {
            hide(&mut names, name);
            names.extend(held.iter().map(|part| join(name, part)));
        }
        Pattern::Tuple(parts) => {
            for (at, part) in parts.iter().enumerate() {
                names = in_arm(&names, &below(held, &at.to_string()), part);
            }
        }
        Pattern::EnumVariant { path, args } => {
            let payload = below(held, path.rsplit([':', '.']).next().unwrap_or(path));
            names = args
                .iter()
                .fold(names, |names, part| in_arm(&names, &payload, part));
        }
        Pattern::EnumStruct { fields, .. } => {
            let parts = fields.iter().map(|(_, part)| part);
            names = parts.fold(names, |names, part| in_arm(&names, &[], part));
        }
        Pattern::Literal(_) | Pattern::Wildcard => {}
    }
    names
}

/// The last statement on each way of a block, a region, an `if` or a `match`; else none.
pub(super) fn ends(node: &Node) -> Vec<&Node> {
    match bare(node) {
        Node::Block { stmts, .. } => stmts.last().into_iter().collect(),
        #[cfg(feature = "std-surface")]
        Node::Region { body, .. } => body.last().into_iter().collect(),
        Node::If {
            then_branch,
            else_branch,
            ..
        } => {
            let other = else_branch.iter().filter_map(|other| other.last());
            then_branch.last().into_iter().chain(other).collect()
        }
        Node::Match { arms, .. } => arms.iter().map(|arm| &arm.body).collect(),
        _ => Vec::new(),
    }
}

impl Flow<'_> {
    /// Each expression that `node` can end in, with the names that hold the value there.
    pub(super) fn ways<'n>(self, names: &[String], node: &'n Node) -> Vec<(Names, &'n Node)> {
        match bare(node) {
            Node::Block { stmts, .. } => self.last(names, stmts),
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.last(names, body),
            Node::If {
                then_branch,
                else_branch,
                ..
            } => {
                let mut ways = self.last(names, then_branch);
                ways.extend(else_branch.iter().flat_map(|other| self.last(names, other)));
                ways
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                let held = self.held(names, scrutinee);
                let ways = arms
                    .iter()
                    .flat_map(|arm| self.ways(&in_arm(names, &held, &arm.pattern), &arm.body));
                ways.collect()
            }
            end => vec![(names.to_vec(), end)],
        }
    }

    fn last<'n>(self, names: &[String], statements: &'n [Node]) -> Vec<(Names, &'n Node)> {
        let Some((last, before)) = statements.split_last() else {
            return Vec::new();
        };
        let mut names = names.to_vec();
        before
            .iter()
            .for_each(|node| self.hand_on(&mut names, node));
        self.ways(&names, last)
    }

    /// The parts of `node` that hold the value: `""` is all of it, `"0"` its first element.
    pub(super) fn held(self, names: &[String], node: &Node) -> Names {
        let ways = self.ways(names, node).into_iter();
        let mut held: Names = ways
            .flat_map(|(names, end)| self.held_at(&names, end))
            .collect();
        held.sort_unstable();
        held.dedup();
        held
    }

    fn held_at(self, names: &[String], end: &Node) -> Names {
        if (self.source)(end) {
            return vec![String::new()];
        }
        let part = |at: String, part: &Node| {
            let held = self.held(names, part).into_iter();
            held.map(move |rest| join(&at, &rest)).collect::<Names>()
        };
        match end {
            Node::Tuple { elements, .. } => {
                let parts = elements.iter().enumerate();
                return parts.flat_map(|(at, e)| part(at.to_string(), e)).collect();
            }
            Node::Call { callee, args, .. } if PAYLOADS.contains(&callee.as_str()) => {
                let parts = args.iter();
                return parts.flat_map(|arg| part(callee.clone(), arg)).collect();
            }
            Node::Try { inner, .. } => {
                let held = self.held(names, inner);
                return [below(&held, "Some"), below(&held, "Ok")].concat();
            }
            _ => {}
        }
        let Some(path) = path(end) else {
            return Vec::new();
        };
        let parts = names.iter().filter_map(|name| {
            let rest = name.strip_prefix(path.as_str())?;
            match rest {
                "" => Some(String::new()),
                rest => rest.strip_prefix('.').map(str::to_string),
            }
        });
        parts.collect()
    }

    /// Is the value of `node` the one, on some way?
    pub(super) fn holds(self, names: &[String], node: &Node) -> bool {
        self.held(names, node).iter().any(String::is_empty)
    }

    /// The names behind the statement `node`.
    pub(super) fn hand_on(self, names: &mut Names, node: &Node) {
        match node {
            Node::Let {
                name, ann, value, ..
            }
            | Node::Const {
                name,
                ty: ann,
                value,
                ..
            } => {
                let held = match ann {
                    Some(_) => Vec::new(),
                    None => self.held(names, value),
                };
                hide(names, name);
                names.extend(held.iter().map(|part| join(name, part)));
            }
            Node::LetTuple {
                names: own, value, ..
            } => {
                let held = self.held(names, value);
                own.iter().for_each(|name| hide(names, name));
                for (at, name) in own.iter().enumerate() {
                    let held = below(&held, &at.to_string());
                    names.extend(held.iter().map(|part| join(name, part)));
                }
            }
            // The name can hold its older value too.
            Node::Assign { name, value, .. } => {
                for part in self.held(names, value) {
                    let own = join(name, &part);
                    if !names.contains(&own) {
                        names.push(own);
                    }
                }
            }
            _ => {}
        }
        names.truncate(MANY);
    }
}
