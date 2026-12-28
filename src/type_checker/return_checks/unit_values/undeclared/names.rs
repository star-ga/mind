// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What each name of a function holds: a type that a line writes, or a value.
//
// Rust today; the MIND replacement is the name pass of the self-hosted checker.

use std::collections::BTreeMap;

use super::super::{Facts, nerve_walk};
use super::read::part_of;
use crate::ast::{FnDefData, Node, Pattern, TypeAnn};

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

/// The names with each value that a line gives them.
pub(super) type Names<'f> = BTreeMap<&'f str, Vec<Held<'f>>>;

struct Binder<'f, 'a> {
    facts: &'f Facts<'a>,
    names: Names<'f>,
}

/// The names of `def`, of its loops, patterns and closures.
pub(super) fn names<'f, 'a: 'f>(facts: &'f Facts<'a>, def: &'f FnDefData) -> Names<'f> {
    let mut binder = Binder {
        facts,
        names: BTreeMap::new(),
    };
    for param in &def.params {
        binder.bind(&param.name, Held::Typed(&param.ty));
    }
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| binder.binds(node));
    }
    binder.names
}

impl<'f, 'a: 'f> Binder<'f, 'a> {
    fn bind(&mut self, name: &'f str, held: Held<'f>) {
        self.names.entry(name).or_default().push(held);
    }

    /// Note the names that `node` binds.
    fn binds(&mut self, node: &'f Node) {
        match node {
            Node::Let {
                name, ann, value, ..
            } => {
                let held = ann.as_ref().map_or(Held::Value(value), Held::Typed);
                self.bind(name, held);
            }
            Node::LetTuple { names, value, .. } => {
                for (at, name) in names.iter().enumerate() {
                    self.bind(name, Held::Part(value, at));
                }
            }
            Node::For {
                var, start, end, ..
            } => self.bind(var, Held::Count(start, end)),
            Node::ForEach {
                var, collection, ..
            } => self.bind(var, Held::Part(collection, 0)),
            Node::Match {
                scrutinee, arms, ..
            } => {
                for arm in arms {
                    self.pattern(&arm.pattern, Held::Value(scrutinee));
                }
            }
            Node::Closure(data, _) => {
                for param in &data.params {
                    self.bind(&param.name, Held::Typed(&param.ty));
                }
            }
            _ => {}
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
