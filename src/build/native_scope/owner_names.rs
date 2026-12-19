// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Owner-bearing type names of one native image (seat ruling row 183, section 2).
//!
//! Both compilers keep ONE bare-name table per image: `LocalTypeAliases` over the
//! merged AST in Rust lowering, and `alias_find` / `ent_resolve` in
//! `examples/mindc_mind/main.mind`, where the last definition wins. That table is
//! exact only when each owner-bearing name (type alias, enum, struct; the kind is
//! not part of the key) has ONE declaration in the whole image: the entry, each
//! imported source, each std seed module, at any depth of a transparent block.
//!
//! A compiler with the `nbtyen01` mark gets [`OwnerScope::prove`]: every duplicate
//! refuses before any lowering (`scope.owner_bearing_name_collision`), equal or
//! not, and the message lists the module paths sorted, so no order wins. An
//! imported struct stays refused (`scope.owner_sensitive_imported_body`). A
//! compiler without the mark keeps the whole-source refusal of every imported
//! alias, enum or struct ([`owner_sensitive_imported_bodies`]).
//!
//! MIND replacement: an owner column in the alias and enum tables of
//! examples/mindc_mind (alias_find by owner and name); it lifts the uniqueness rule.

use crate::ast::Node;
use crate::build::native_scope::NativeSourceSet;
use std::collections::BTreeMap;

const COLLISION: &str = "scope.owner_bearing_name_collision";

/// The bare name and kind word of an owner-bearing declaration.
fn owner_bearing(node: &Node) -> Option<(&str, &'static str)> {
    match node {
        Node::TypeAlias { name, .. } => Some((name, "type alias")),
        Node::EnumDef { name, .. } => Some((name, "enum")),
        Node::StructDef { name, .. } => Some((name, "struct")),
        _ => None,
    }
}

/// Every owner-bearing declaration of `items` as (name, kind, span start), ALL of
/// them, top level and inside each transparent `module NAME { .. }` block.
pub(crate) fn declarations<'a>(items: &'a [Node], out: &mut Vec<(&'a str, &'static str, usize)>) {
    for item in items {
        if let Some((name, kind)) = owner_bearing(item) {
            out.push((name, kind, item.span().start()));
        } else if let Node::Block { stmts, .. } = item {
            declarations(stmts, out);
        }
    }
}

/// The owner of each user source and the decision the selected compiler allows.
pub(crate) struct OwnerScope {
    /// The selected compiler carries the `nbtyen01` mark.
    pub(crate) marked: bool,
    /// (module path, start offset in the composed user region, is the entry).
    owners: Vec<(String, usize, bool)>,
}

impl OwnerScope {
    pub(crate) fn new(set: &NativeSourceSet, marked: bool) -> Self {
        let owners = match set {
            NativeSourceSet::SingleFile { .. } => vec![("crate".to_string(), 0, true)],
            NativeSourceSet::Project { sources } => {
                let mut start = 0;
                sources
                    .iter()
                    .map(|s| {
                        let owner = (s.module_path.clone(), start, s.is_entry);
                        // `native_image::compose_user_region` joins sources with one `\n`.
                        start += s.source.len() + 1;
                        owner
                    })
                    .collect()
            }
        };
        OwnerScope { marked, owners }
    }

    /// The module that owns the user-region byte `at`, and whether it is the entry.
    fn owner(&self, at: usize) -> (&str, bool) {
        let i = self.owners.partition_point(|(_, start, _)| *start <= at);
        let (path, _, entry) = &self.owners[i.saturating_sub(1)];
        (path, *entry)
    }

    /// The proof of ruling section 2.2 over the parsed user region `user` (entry and
    /// imports, one parse of the composed region) and, when the user declares any
    /// owner-bearing name, the std seed modules `std` (module name, parsed items).
    /// Runs before any lowering. A compiler without the mark gets `Ok`: its old
    /// refusals stand ([`owner_sensitive_imported_bodies`] and the lane profile).
    pub(crate) fn prove<'s>(
        &self,
        user: &[Node],
        std: impl FnOnce() -> Option<Vec<(&'s str, &'s [Node])>>,
    ) -> Result<(), String> {
        if !self.marked {
            return Ok(());
        }
        let mut found = Vec::new();
        declarations(user, &mut found);
        if found.is_empty() {
            return Ok(());
        }
        let mut seen: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        let mut structs = Vec::new();
        for (name, kind, at) in &found {
            let (module, entry) = self.owner(*at);
            seen.entry(*name).or_default().push(module.to_string());
            if *kind == "struct" && !entry {
                structs.push(format!("{module} (struct)"));
            }
        }
        let Some(std) = std() else {
            return Err(format!(
                "the std seed modules of the image could not be read, so the names they \
                 declare cannot be compared with the user declarations. No artifact written. \
                 ({COLLISION})"
            ));
        };
        for (module, items) in std {
            let mut decls = Vec::new();
            declarations(items, &mut decls);
            for (name, _, _) in decls {
                seen.entry(name).or_default().push(format!("std.{module}"));
            }
        }
        let collisions: Vec<String> = seen
            .into_iter()
            .filter(|(_, owners)| owners.len() > 1)
            .map(|(name, mut owners)| {
                owners.sort();
                format!("`{name}` ({})", owners.join(", "))
            })
            .collect();
        if !collisions.is_empty() {
            return Err(format!(
                "owner-bearing name(s) declared more than once in the image: {}. Both \
                 compilers keep one bare-name table per image, so each lookup would bind \
                 one declaration for every owner. Every duplicate is refused, equal or \
                 not, before lowering. No artifact written. ({COLLISION})",
                collisions.join("; ")
            ));
        }
        if !structs.is_empty() {
            return Err(imported_refusal(&structs));
        }
        Ok(())
    }
}

/// The refusal text of an imported owner-bearing declaration (the old key).
pub(crate) fn imported_refusal(offenders: &[String]) -> String {
    format!(
        "imported module(s) {offenders:?} carry an owner-bearing declaration, whose meaning \
         depends on which module declares it. The merged image is lowered under a single \
         owner, so an imported body would be lowered under an owner that is not its own. \
         Refusing rather than binding it to the wrong owner. \
         (scope.owner_sensitive_imported_body)"
    )
}

/// The refusal of a compiler WITHOUT the `nbtyen01` mark: every non-entry source
/// that declares an alias, an enum or a struct anywhere, used or not, also inside
/// a transparent module block (the whole-source restriction of the earlier lane).
#[cfg(feature = "cross-module-imports")]
pub(crate) fn owner_sensitive_imported_bodies(
    sources: &[crate::build::native_scope::NativeSource],
) -> Vec<String> {
    sources
        .iter()
        .filter(|src| !src.is_entry)
        .filter_map(|src| {
            let module = std::str::from_utf8(&src.source)
                .ok()
                .and_then(|text| crate::parser::parse(text).ok())?;
            let mut found = Vec::new();
            declarations(&module.items, &mut found);
            let (_, kind, _) = found.first()?;
            Some(format!("{} ({kind})", src.module_path))
        })
        .collect()
}

#[cfg(test)]
#[path = "owner_names_tests.rs"]
mod tests;
