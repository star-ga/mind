// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A type alias at the head of a record literal, of a variant or of a pattern.
//!
//! With `type F = P;`, in the file or in one that it imports, the literal `F { y: 5, x: 1 }` is a `P`, and with `type G = E;` the path
//! `G::V` is `E::V`. The passes behind the parser look a head up by its name: one that finds no
//! declaration keeps the fields in the order of the text and takes the first variant. So the
//! head gets the name that the alias stands for here, before any of them.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::{BTreeMap, BTreeSet};

use super::walk;
use crate::ast::{Literal, Node, Pattern, TypeAnn};
use crate::parser::P;
use crate::parser::forms::Forms;

/// Each head of `items` that is an alias of the file becomes the type that the alias names.
pub(super) fn apply(forms: Forms, items: &mut [Node], p: &P<'_>) {
    if !forms.types && !imports_alias(p) {
        return;
    }
    let mut found = Aliases::default();
    found.collect(items);
    found.targets.retain(|name, _| !found.types.contains(name));
    if found.targets.is_empty() && !imports_alias(p) {
        return;
    }
    let heads = Heads { own: found, p };
    for item in items {
        walk(item, &mut |node| heads.node(node));
    }
}

/// Can the file name an alias of a module that it imports?
#[cfg(feature = "cross-module-imports")]
pub(super) fn imports_alias(p: &P<'_>) -> bool {
    !p.import_paths.is_empty() && p.enum_scope.has_alias()
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn imports_alias(_: &P<'_>) -> bool {
    false
}

#[cfg(feature = "cross-module-imports")]
fn imported(p: &P<'_>, name: &str) -> Option<String> {
    p.enum_scope.imported_alias(name, &p.import_paths)
}

#[cfg(not(feature = "cross-module-imports"))]
fn imported(_: &P<'_>, _: &str) -> Option<String> {
    None
}

#[derive(Default)]
struct Aliases {
    targets: BTreeMap<String, String>,
    /// A struct or an enum of the file with the name of an alias is the one that a head means.
    types: BTreeSet<String>,
}

impl Aliases {
    fn collect(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::TypeAlias {
                    name,
                    target: TypeAnn::Named(target),
                    ..
                } => _ = self.targets.insert(name.clone(), target.clone()),
                Node::StructDef { name, .. } | Node::EnumDef { name, .. } => {
                    self.types.insert(name.clone());
                }
                Node::Block { stmts, .. } => self.collect(stmts),
                _ => {}
            }
        }
    }
}

struct Heads<'p, 'a> {
    own: Aliases,
    p: &'p P<'a>,
}

impl Heads<'_, '_> {
    /// What the alias `name` stands for, through each alias on the way. An alias that leads back
    /// to itself names no type: the type check refuses it.
    fn target(&self, name: &str) -> Option<String> {
        if self.own.types.contains(name) {
            return None;
        }
        let mut at = name;
        for _ in 0..=self.own.targets.len() {
            match self.own.targets.get(at) {
                Some(next) => at = next,
                None => {
                    let own = || (at != name).then(|| at.to_string());
                    return imported(self.p, at).or_else(own);
                }
            }
        }
        None
    }

    /// `F::V` with the enum that `F` names, as the parser writes a path of that enum.
    fn variant(&self, path: &str) -> Option<String> {
        let (head, variant) = path.rsplit_once("::")?;
        let path = format!("{}::{variant}", self.target(&head.replace("::", "."))?);
        Some(self.p.module_variant_key(&path).unwrap_or(path))
    }

    fn head(&self, name: &mut String) {
        let of_type = || self.target(name);
        if let Some(meant) = self.variant(name).or_else(of_type) {
            *name = meant;
        }
    }

    fn path(&self, name: &mut String) {
        if let Some(meant) = self.variant(name) {
            *name = meant;
        }
    }

    fn node(&self, node: &mut Node) {
        match node {
            Node::StructLit { name, .. } => self.head(name),
            Node::Lit(Literal::Ident(name), _) => self.path(name),
            Node::Call { callee, .. } => self.path(callee),
            Node::Match { arms, .. } => {
                arms.iter_mut()
                    .for_each(|arm| self.pattern(&mut arm.pattern));
            }
            _ => {}
        }
    }

    fn pattern(&self, pattern: &mut Pattern) {
        match pattern {
            Pattern::Tuple(parts) => parts.iter_mut().for_each(|part| self.pattern(part)),
            Pattern::EnumVariant { path, args } => {
                self.path(path);
                args.iter_mut().for_each(|part| self.pattern(part));
            }
            Pattern::EnumStruct { path, fields } => {
                self.head(path);
                fields.iter_mut().for_each(|(_, part)| self.pattern(part));
            }
            Pattern::Ident(name) => self.path(name),
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }
}
