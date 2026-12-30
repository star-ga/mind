// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The types of a project that several modules read, each read in the module that declares it.
//!
//! Every module reads the struct schemas and enum payloads of the project's table. An alias in
//! one of them means what it means to its owner: a reader may not import that alias, or may
//! have one of the same name. So each alias is replaced by its target once, here. Any other
//! name stays as written, unless the owner would read another declaration by it.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

use super::{Registry, current_module_path};
use crate::ast::TypeAnn;
use crate::eval::type_aliases::each_name;
use crate::project::one_read::Tree;

/// Rewrite the schemas, payload types and alias targets of `enums`, made from `parsed`, for every
/// reader: an alias of an alias of a second module ends at its type. The bundled std keeps what it has: both of its build paths must agree.
pub(crate) fn resolve_owner_types<M: Tree>(
    parsed: &[(String, M)],
    enums: &mut crate::ir::GlobalEnums,
) {
    let registry = &enums.qualified;
    #[cfg(feature = "std-surface")]
    for (path, module) in parsed {
        let module: &crate::ast::Module = module.borrow();
        // In the order of the first collection: the last struct of a bare name stays the last.
        let mut pending: Vec<&crate::ast::Node> = module.items.iter().rev().collect();
        while let Some(item) = pending.pop() {
            match item {
                crate::ast::Node::Block { stmts, .. } => pending.extend(stmts.iter().rev()),
                crate::ast::Node::StructDef { name, .. } => {
                    let key = format!("{path}.{name}");
                    let Some(schema) = enums.qualified_structs.get_mut(&key) else {
                        continue;
                    };
                    if !path.starts_with("std.") {
                        let read = |ty: &TypeAnn| registry.owner_meaning(ty, path);
                        let types: Vec<TypeAnn> = schema.1.iter().map(read).collect();
                        if types != schema.1 {
                            let written = std::mem::replace(&mut schema.1, types);
                            enums.written_fields.entry(key).or_insert(written);
                        }
                    }
                    enums.structs.insert(name.clone(), schema.clone());
                }
                _ => {}
            }
        }
    }
    #[cfg(not(feature = "std-surface"))]
    let _ = parsed;
    let payloads = registry.payloads_of_owners(&|ty, owner| registry.owner_meaning(ty, owner));
    let mut targets = registry.alias_targets.clone();
    for (source, target) in &mut targets {
        let owner = source.rsplit_once('.').map(|(owner, _)| owner);
        if let Some(owner) = owner.filter(|owner| !owner.starts_with("std.")) {
            *target = registry.owner_meaning(target, owner);
            if let Some(end) = registry.far_end(source, owner) {
                *target = TypeAnn::Named(end);
            }
        }
    }
    let registry = std::sync::Arc::make_mut(&mut enums.qualified);
    registry.payload_types = payloads;
    registry.alias_targets = targets;
}

/// The first name in `ty` that the current module, which imports `imports` and declares `own`,
/// cannot see and that is, elsewhere in the project, an alias of a number other than an `i64`.
pub(crate) fn hidden_number_in(
    ty: &TypeAnn,
    imports: &[String],
    own: &BTreeSet<String>,
) -> Option<String> {
    let scope = current_module_path();
    if scope.as_deref().is_some_and(|m| m.starts_with("std.")) {
        return None;
    }
    crate::ir::with_global_enums(|global| {
        let found = RefCell::new(None);
        each_name(ty.clone(), &|name| {
            let registry = &global.qualified;
            if !own.contains(name) && registry.hides_number(name, scope.as_deref(), imports) {
                found.borrow_mut().get_or_insert_with(|| name.to_string());
            }
            None
        });
        found.into_inner()
    })
}

impl Registry {
    /// The payload types of each variant, each type as `read` gives it for the module that declares
    /// the enum. Those of std stay.
    pub(crate) fn payloads_of_owners(
        &self,
        read: &dyn Fn(&TypeAnn, &str) -> TypeAnn,
    ) -> BTreeMap<String, Vec<TypeAnn>> {
        let mut payloads = self.payload_types.clone();
        for (source, key) in &self.type_keys {
            let owner = source.rsplit_once('.').map_or("", |(owner, _)| owner);
            if owner.starts_with("std.") {
                continue;
            }
            let first = format!("{key}::");
            let all = payloads.range_mut(first.clone()..);
            for (_, types) in all.take_while(|(variant, _)| variant.starts_with(&first)) {
                types.iter_mut().for_each(|ty| *ty = read(ty, owner));
            }
        }
        payloads
    }

    /// The struct or the enum of another module at the end of the alias `source`, where the module
    /// `owner` of the alias means another type by its bare name.
    fn far_end(&self, source: &str, owner: &str) -> Option<String> {
        let end = self.behind_alias(source);
        let (of, bare) = end.rsplit_once('.')?;
        if of == owner || end.starts_with("std.") || self.alias_written.contains_key(&end) {
            return None;
        }
        let here = self.declared_source(bare, Some(owner), self.imports_of(owner));
        here.is_some_and(|here| here != end).then_some(end)
    }

    /// `ty`, written in module `owner`, with each alias in it replaced by its target.
    fn owner_meaning(&self, ty: &TypeAnn, owner: &str) -> TypeAnn {
        each_name(ty.clone(), &|name| {
            self.alias_meaning(name, owner, owner, &BTreeSet::new())
        })
    }

    /// What `name`, written in module `scope`, must be written as in a type of `owner`; `None`
    /// where it may stay, also for a cycle of aliases.
    fn alias_meaning(
        &self,
        name: &str,
        scope: &str,
        owner: &str,
        seen: &BTreeSet<String>,
    ) -> Option<TypeAnn> {
        let source = self.declared_source(name, Some(scope), self.imports_of(scope))?;
        if let Some(target) = self.alias_written.get(&source) {
            let mut seen = seen.clone();
            if !seen.insert(source.clone()) {
                return None;
            }
            let (of, _) = source.rsplit_once('.')?;
            return Some(each_name(target.clone(), &|inner| {
                self.alias_meaning(inner, of, owner, &seen)
            }));
        }
        // A struct or an enum behind an alias: the owner may read another one by that name.
        let other = scope != owner
            && !source.starts_with("std.")
            && self
                .declared_source(name, Some(owner), self.imports_of(owner))
                .as_ref()
                != Some(&source);
        other.then_some(TypeAnn::Named(source))
    }

    /// Would `name` in module `scope` be read as an `i64` although an alias of the project
    /// gives it to another number? A struct or an enum of that name keeps the name, and an
    /// ambiguous name has its own refusal.
    fn hides_number(&self, name: &str, scope: Option<&str>, imports: &[String]) -> bool {
        if self.declared_source(name, scope, imports).is_some()
            || !self.bare_denotations(name, imports).is_empty()
        {
            return false;
        }
        let named = |source: &str| {
            source
                .rsplit_once('.')
                .is_some_and(|(_, bare)| bare == name)
        };
        let is_alias = |source: &String| self.alias_written.contains_key(source);
        if self.declared_types.iter().any(|s| named(s) && !is_alias(s)) {
            return false;
        }
        let written = TypeAnn::Named(name.to_string());
        self.alias_written.keys().any(|source| {
            named(source)
                && !source.starts_with("std.")
                && source
                    .rsplit_once('.')
                    .is_some_and(|(of, _)| other_number(&self.owner_meaning(&written, of)))
        })
    }
}

/// A number whose value an `i64` does not stand for.
fn other_number(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarU32 | TypeAnn::ScalarF32 | TypeAnn::ScalarF64 => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "u64" | "f32" | "f64"
        ),
        _ => false,
    }
}
