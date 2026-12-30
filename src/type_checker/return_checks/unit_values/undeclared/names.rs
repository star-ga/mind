// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What each name of a function holds where it is read: a type that a line writes, or a value.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeMap;

use super::super::{Facts, nerve_walk};
use super::read::part_of;
use crate::ast::{FnDefData, Literal, Node, Param, Pattern, TypeAnn};

/// What a name holds.
#[derive(Clone, Copy)]
pub(super) enum Held<'f> {
    Typed(&'f TypeAnn),
    Value(&'f Node),
    /// The counter between two bounds.
    Count(&'f Node, &'f Node),
    /// The part with this number of a value.
    Part(&'f Node, usize),
    Unseen,
}

/// The names of one function, each by its scope: a use has the innermost line that binds it there.
pub(super) struct Names<'f> {
    held: Vec<Held<'f>>,
    /// The uses inside of the function: the place in `held`, `None` for a name that is not its own.
    uses: BTreeMap<*const Node, Option<usize>>,
}

impl<'f> Names<'f> {
    /// The place of what the name `node` holds, `None` for one from outside of the function.
    pub(super) fn at(&self, node: &'f Node) -> Option<usize> {
        *self.uses.get(&std::ptr::from_ref(node))?
    }

    pub(super) fn held(&self, at: usize) -> Held<'f> {
        self.held[at]
    }
}

struct Binder<'f, 'a> {
    facts: &'f Facts<'a>,
    names: Names<'f>,
    /// The names of the open scopes, the innermost one at the end.
    open: Vec<(&'f str, usize)>,
}

/// The names of `def`, of its loops, patterns and closures.
pub(super) fn names<'f, 'a: 'f>(facts: &'f Facts<'a>, def: &'f FnDefData) -> Names<'f> {
    let mut binder = Binder {
        facts,
        names: Names {
            held: Vec::new(),
            uses: BTreeMap::new(),
        },
        open: Vec::new(),
    };
    binder.body(&def.params, &def.body);
    binder.names
}

impl<'f, 'a: 'f> Binder<'f, 'a> {
    fn bind(&mut self, name: &'f str, held: Held<'f>) {
        self.open.push((name, self.names.held.len()));
        self.names.held.push(held);
    }

    /// What `inside` binds is gone behind it.
    fn scope(&mut self, inside: impl FnOnce(&mut Self)) {
        let outside = self.open.len();
        inside(self);
        self.open.truncate(outside);
    }

    fn list(&mut self, stmts: &'f [Node]) {
        self.scope(|binder| stmts.iter().for_each(|stmt| binder.node(stmt)));
    }

    fn body(&mut self, params: &'f [Param], stmts: &'f [Node]) {
        self.scope(|binder| {
            for param in params {
                binder.bind(&param.name, Held::Typed(&param.ty));
            }
            binder.list(stmts);
        });
    }

    fn uses(&mut self, node: &'f Node, name: &str) {
        let own = self.open.iter().rev().find(|(of, _)| *of == name);
        let at = own.map(|(_, at)| *at);
        self.names.uses.insert(std::ptr::from_ref(node), at);
    }

    /// Note the names that `node` binds and those that it reads or sets.
    fn node(&mut self, node: &'f Node) {
        match node {
            Node::Lit(Literal::Ident(name), _) => self.uses(node, name),
            Node::Assign { name, value, .. } => {
                self.node(value);
                self.uses(node, name);
            }
            Node::Let {
                name, ann, value, ..
            } => {
                self.node(value);
                let held = ann.as_ref().map_or(Held::Value(value), Held::Typed);
                self.bind(name, held);
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value);
                for (at, name) in names.iter().enumerate() {
                    self.bind(name, Held::Part(value, at));
                }
            }
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.list(stmts),
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                self.list(then_branch);
                self.list(else_branch.as_deref().unwrap_or_default());
            }
            Node::While { cond, body, .. } => {
                self.node(cond);
                self.list(body);
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start);
                self.node(end);
                self.scope(|binder| {
                    binder.bind(var, Held::Count(start, end));
                    binder.list(body);
                });
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection);
                self.scope(|binder| {
                    binder.bind(var, Held::Part(collection, 0));
                    binder.list(body);
                });
            }
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee);
                for arm in arms {
                    self.scope(|binder| {
                        binder.pattern(&arm.pattern, Held::Value(scrutinee));
                        arm.guard.iter().for_each(|guard| binder.node(guard));
                        binder.node(&arm.body);
                    });
                }
            }
            Node::Closure(data, _) => self.body(&data.params, &data.body),
            _ => nerve_walk::for_each_child(node, &mut |child| self.node(child)),
        }
    }

    /// Note the names of `pattern`, which takes `held`.
    fn pattern(&mut self, pattern: &'f Pattern, held: Held<'f>) {
        let facts = self.facts;
        let typed = |ty: Option<&'f TypeAnn>| ty.map_or(Held::Unseen, Held::Typed);
        let part = |at: usize| match held {
            Held::Value(of) => Held::Part(of, at),
            Held::Typed(ty) => typed(part_of(facts, ty, at)),
            _ => Held::Unseen,
        };
        match pattern {
            Pattern::Ident(name) if name == "None" => {}
            Pattern::Ident(name) => self.bind(name, held),
            Pattern::Tuple(parts) => {
                for (at, inner) in parts.iter().enumerate() {
                    self.pattern(inner, part(at));
                }
            }
            Pattern::EnumVariant { path, args } => {
                let built_in = matches!(path.as_str(), "Some" | "Ok" | "Err");
                let variant = facts.variant(path).filter(|_| !built_in);
                for (at, inner) in args.iter().enumerate() {
                    let held = match variant {
                        Some(variant) => typed(variant.payload.get(at)),
                        None => part(usize::from(path == "Err")),
                    };
                    self.pattern(inner, held);
                }
            }
            Pattern::EnumStruct { path, fields } => {
                let variant = facts.variant(path);
                for (field, inner) in fields {
                    let payload = variant.and_then(|variant| {
                        let at = variant.field_names.iter().position(|name| name == field)?;
                        variant.payload.get(at)
                    });
                    self.pattern(inner, typed(payload));
                }
            }
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }
}
