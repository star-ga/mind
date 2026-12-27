// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare pattern of a name that several enums have means the enum of the value it matches.
//!
//! The arm is written with that enum, so the checker and the engines read one name. Where no
//! type gives the enum and no arm of the `match` writes it, the pattern stays bare and the
//! checker refuses it (`type_checker::resolve::bare_variants`). A bare call that the type of its
//! place decides (`built_in_sums`) is written with its enum in the same way.

use std::collections::BTreeSet;

use super::ty::{Ty, payload};
use super::variants::{enum_of, target};
use super::{Engine, Typer, lowering};
use crate::ast::{MatchArm, Module, Node, Pattern, TypeAnn};
use crate::eval::callees;
use crate::eval::closures::node_children_mut;
use crate::eval::sum_methods::prelude_variant;
use crate::eval::type_aliases::LocalTypeAliases;

/// `module` with each such arm and call written with its enum; `None` when no type gives one.
pub(crate) fn qualified(module: &Module) -> Option<Module> {
    let aliases = LocalTypeAliases::new(&module.items);
    let _aliases = aliases.install();
    callees::install(module, &aliases);
    let table = lowering::table(module);
    let mut typer = Typer::new(&table, Engine::Lowering);
    // Module-level bindings first: a function above them reads them too.
    for functions in [false, true] {
        for item in &module.items {
            if functions == matches!(item, Node::FnDef(..) | Node::Block { .. }) {
                typer.item(item);
            }
        }
    }
    if typer.owned.is_empty() && typer.built_in.is_empty() {
        return None;
    }
    let mut out = module.clone();
    out.items.iter_mut().for_each(|item| typer.apply(item));
    Some(out)
}

/// The variants of the module and of its project, `E::X`, and the predeclared ones.
fn variants(typer: &Typer) -> BTreeSet<String> {
    let mut found: BTreeSet<String> = typer.decls.schemas().variants().cloned().collect();
    crate::ir::with_global_enums(|g| {
        found.extend(g.variant_tags.keys().cloned());
        #[cfg(feature = "cross-module-imports")]
        found.extend(g.qualified.variant_tags.keys().cloned());
    });
    let predeclared = ["Option::Some", "Option::None", "Result::Ok", "Result::Err"];
    found.extend(predeclared.map(String::from));
    found
}

fn last(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

/// The keys of `all` with the variant `name`.
fn owners<'a>(all: &'a BTreeSet<String>, name: &'a str) -> impl Iterator<Item = &'a String> {
    all.iter().filter(move |v| last(v) == name)
}

/// The enum that an arm writes in front of its variant.
fn written_enum(arms: &[MatchArm]) -> Option<String> {
    arms.iter().find_map(|arm| match &arm.pattern {
        Pattern::EnumVariant { path, .. } | Pattern::EnumStruct { path, .. } => {
            Some(enum_of(path).to_string()).filter(|name| !name.is_empty())
        }
        _ => None,
    })
}

impl Typer<'_> {
    /// Is some variant name the name of variants of several enums?
    pub(super) fn has_shared_names(&self) -> bool {
        let all = variants(self);
        let mut seen = BTreeSet::new();
        !all.iter().all(|v| seen.insert(last(v)))
    }

    /// Write the enum of the matched value, of type `of`, into the bare arms that need it.
    pub(super) fn own_patterns(&mut self, arms: &mut [MatchArm], of: &Ty) {
        // Only a list of parts holds a bare variant.
        let parts =
            |arm: &MatchArm| !matches!(arm.pattern, Pattern::Literal(_) | Pattern::Ident(_));
        if !arms.iter().any(parts) {
            return;
        }
        let written = written_enum(arms);
        let all = variants(self);
        for arm in arms {
            if self.own_pattern(&mut arm.pattern, of, written.as_deref(), &all) {
                self.changed = true;
                let span = (arm.span.start(), arm.span.end());
                self.owned.insert(span, arm.pattern.clone());
            }
            if self.has_two_sums() {
                self.count_parts(&arm.pattern, arm.span);
            }
        }
    }

    /// The key `E::X` of the variant `name` of the enum `of`; of `written` where `of` is none.
    fn key_in(&self, of: &Ty, written: Option<&str>, name: &str) -> Option<String> {
        if let Some(found) = self.sum_pattern(of, name) {
            return Some(found);
        }
        let of = match of {
            Ty::Is(ty) => match target(ty) {
                TypeAnn::Named(of) => Some(self.decls.enum_key(of)),
                TypeAnn::Generic { name, .. } => Some(name.clone()),
                _ => None,
            },
            _ => None,
        };
        let has = |owner: &str| {
            let key = format!("{owner}::{name}");
            let known = prelude_variant(&key).is_some() || self.decls.payload(&key).is_some();
            known.then_some(key)
        };
        // A known enum of the value is the only answer: a written one stands in for no type.
        match of.as_deref() {
            Some(owner) => has(owner),
            None => written.and_then(has),
        }
    }

    /// The variant `name` as one of the enum `of` of the value, where that enum has none of this
    /// name: an arm tests the place of a variant, so one of another enum took a value of `of`. The
    /// check of the types refuses the path that this gives, and names the enum.
    fn other_enum(&self, of: &Ty, name: &str, all: &BTreeSet<String>) -> Option<String> {
        // `Ok(..)` on an `Option` has its own report.
        let Ty::Is(ty) = of else { return None };
        if of.is_sum() && matches!(name, "Some" | "None" | "Ok" | "Err") {
            return None;
        }
        let owner = match target(ty) {
            TypeAnn::Named(of) => self.decls.enum_key(of),
            TypeAnn::Generic { name, .. } => name.clone(),
            _ => return None,
        };
        let mut own = all.iter().filter(|v| enum_of(v) == owner).peekable();
        let is_enum = own.peek().is_some();
        (is_enum && own.all(|v| last(v) != name)).then(|| format!("{owner}::{name}"))
    }

    /// Qualify `pattern` and the patterns below it; `true` when one of them changed.
    fn own_pattern(
        &self,
        pattern: &mut Pattern,
        of: &Ty,
        written: Option<&str>,
        all: &BTreeSet<String>,
    ) -> bool {
        let bare = |path: &str| !path.contains([':', '.']);
        match pattern {
            Pattern::EnumVariant { path, args } => {
                let mut changed = false;
                let mut key = path.clone();
                if bare(path) && owners(all, path).count() > 1 {
                    if let Some(found) = self.key_in(of, written, path) {
                        key.clone_from(&found);
                        *path = found;
                        changed = true;
                    }
                } else if bare(path) {
                    key = owners(all, path).next().cloned().unwrap_or(key);
                    if let Some(other) = self.other_enum(of, path, all) {
                        *path = other;
                        return true;
                    }
                }
                for (i, arg) in args.iter_mut().enumerate() {
                    let part = match last(&key) {
                        "Some" | "Ok" if of.is_sum() => payload(of, 0),
                        "Err" if of.is_sum() => payload(of, 1),
                        _ => self.payload_of(&key, |_, at| at == i),
                    };
                    changed |= self.own_pattern(arg, &part, None, all);
                }
                changed
            }
            Pattern::EnumStruct { path, fields } => {
                let mut changed = false;
                for (field, part) in fields {
                    let ty = self.payload_of(path, |name, _| name == Some(field.as_str()));
                    changed |= self.own_pattern(part, &ty, None, all);
                }
                changed
            }
            Pattern::Tuple(parts) => {
                let types = match of {
                    Ty::Is(TypeAnn::Tuple { elements }) => elements.as_slice(),
                    _ => &[],
                };
                let mut changed = false;
                for (i, part) in parts.iter_mut().enumerate() {
                    let ty = types.get(i).map_or(Ty::No, Ty::of);
                    changed |= self.own_pattern(part, &ty, None, all);
                }
                changed
            }
            Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => false,
        }
    }

    /// Copy the qualified arms and calls into `node` and everything below it.
    fn apply(&self, node: &mut Node) {
        match node {
            Node::FnDef(fd, _) => fd.body.iter_mut().for_each(|stmt| self.apply(stmt)),
            Node::Closure(data, _) => data.body.iter_mut().for_each(|stmt| self.apply(stmt)),
            Node::Call { callee, span, .. } => {
                if let Some(found) = self.built_in.get(&(span.start(), span.end())) {
                    callee.clone_from(found);
                }
            }
            Node::Match { arms, .. } => {
                for arm in arms {
                    if let Some(found) = self.owned.get(&(arm.span.start(), arm.span.end())) {
                        arm.pattern = found.clone();
                    }
                }
            }
            _ => {}
        }
        node_children_mut(node)
            .into_iter()
            .for_each(|child| self.apply(child));
    }
}
