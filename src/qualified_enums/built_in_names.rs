// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a bare `Ok`, `Err`, `Some` or `None` means in a file that imports an enum of the program
//! with the name `Result` or `Option`.
//!
//! `Result` without type arguments is the enum of the program, `Result<T, E>` the built-in one.
//! Where neither the file nor a module that it reaches writes the built-in one, a bare variant
//! can only be the one of the program, and the parser writes its key.

use std::cell::RefCell;
use std::collections::BTreeSet;

use super::{Registry, canonical_module};
use crate::ast::{Module, Node, TypeAnn};
use crate::eval::type_names::each_type;
use crate::project::one_read::Tree;

/// The enums that each program has without a declaration, with their variants.
const BUILT_IN: [(&str, [&str; 2]); 2] = [("Option", ["None", "Some"]), ("Result", ["Err", "Ok"])];

/// The built-in enums in `ty`.
fn in_type(ty: &TypeAnn, found: &mut BTreeSet<&'static str>) {
    match ty {
        TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => in_type(element, found),
        TypeAnn::Ref { target, .. } => in_type(target, found),
        TypeAnn::Tuple { elements } => elements.iter().for_each(|part| in_type(part, found)),
        TypeAnn::Generic { name, args } => {
            let family = BUILT_IN.iter().find(|(family, _)| family == name);
            found.extend(family.map(|(family, _)| *family));
            args.iter().for_each(|part| in_type(part, found));
        }
        _ => {}
    }
}

/// The built-in enums that `items` write with type arguments.
fn written(items: &[Node]) -> BTreeSet<&'static str> {
    let found = RefCell::new(BTreeSet::new());
    let note = |ty: &TypeAnn| {
        in_type(ty, &mut found.borrow_mut());
        ty.clone()
    };
    let mut pending: Vec<&Node> = items.iter().collect();
    while let Some(item) = pending.pop() {
        match item {
            Node::Block { stmts, .. } => pending.extend(stmts),
            Node::ImplBlock { methods, .. } => pending.extend(methods),
            Node::TypeAlias { target, .. } => drop(note(target)),
            _ => each_type(&mut item.clone(), &note),
        }
    }
    found.into_inner()
}

/// Is `source`, `owner.Name`, an enum with the name of a built-in one?
pub(super) fn has_built_in_name(source: &str) -> bool {
    let name = source.rsplit('.').next();
    BUILT_IN.iter().any(|(family, _)| name == Some(family))
}

/// Does the import `path` give the enum `source`, `owner.Name`? `use owner` does, and for a
/// built-in name `use owner.Name` too.
pub(super) fn gives(path: &str, source: &str) -> bool {
    let import = canonical_module(path);
    source
        .rsplit_once('.')
        .is_some_and(|(owner, _)| import == owner)
        || (has_built_in_name(source) && import == source)
}

impl super::ParseScope {
    /// The bare variants that can only be those of an imported `Option` or `Result`: the name,
    /// its key and the number of its values.
    pub(crate) fn plain_variants(&self, imports: &[String]) -> Vec<(&'static str, String, usize)> {
        let of = |current: &str| self.registry.plain_variants(imports, current);
        self.current.as_deref().map_or_else(Vec::new, of)
    }
}

impl Registry {
    /// Note the modules of `parsed` that write a built-in enum, where the program has an enum of
    /// that name too.
    pub(super) fn note_built_in_sums<M: Tree>(&mut self, parsed: &[(String, M)]) {
        if !self
            .type_keys
            .keys()
            .any(|source| has_built_in_name(source))
        {
            return;
        }
        for (owner, module) in parsed {
            let module: &Module = module.borrow();
            let names = written(&module.items).into_iter();
            let names = names.map(|family| format!("{owner}.{family}"));
            self.built_in_sums.extend(names);
        }
    }

    /// Does `module`, or a module that it reaches by its imports, write the built-in `family`?
    fn reaches_built_in(&self, family: &str, module: &str, imports: &[String]) -> bool {
        let mut seen = BTreeSet::from([module.to_string()]);
        let mut pending = vec![module.to_string()];
        pending.extend(imports.iter().map(|path| canonical_module(path)));
        while let Some(module) = pending.pop() {
            // `use r.Result` names a type of the module `r`.
            let owner = module.rsplit_once('.').map(|(owner, _)| owner.to_string());
            if self.exported_types.contains(&module) {
                pending.extend(owner.filter(|owner| seen.insert(owner.clone())));
            }
            if self.built_in_sums.contains(&format!("{module}.{family}")) {
                return true;
            }
            for import in self.imports_of(&module) {
                let import = canonical_module(import);
                if seen.insert(import.clone()) {
                    pending.push(import);
                }
            }
        }
        false
    }

    /// Each `Option` or `Result` that module `current` imports: the name, the key, and whether the
    /// module writes the built-in one too.
    pub(crate) fn imported_sums(&self, current: &str) -> Vec<(&'static str, String, bool)> {
        let imports = self.imports_of(current);
        let sum = |(family, _): (&'static str, [&str; 2])| {
            let key = self.imported_sum(family, imports, current)?;
            let written = self.built_in_sums.contains(&format!("{current}.{family}"));
            Some((family, key, written))
        };
        BUILT_IN.into_iter().filter_map(sum).collect()
    }

    /// The key of the one enum of the program that `family` names in module `current` through its
    /// imports.
    fn imported_sum(&self, family: &str, imports: &[String], current: &str) -> Option<String> {
        if self.exported_types.named(family).is_empty()
            || self.declared_types.contains(&format!("{current}.{family}"))
        {
            return None;
        }
        self.imported_enum_key(family, imports).ok()?
    }

    /// The bare variants that can only be those of an imported `Option` or `Result` in module
    /// `current`: the name, its key and the number of its values. A name that another enum of the
    /// file has too is not among them.
    fn plain_variants(
        &self,
        imports: &[String],
        current: &str,
    ) -> Vec<(&'static str, String, usize)> {
        let mut found = Vec::new();
        for (family, variants) in BUILT_IN {
            let Some(owner) = self.imported_sum(family, imports, current) else {
                continue;
            };
            if self.reaches_built_in(family, current, imports) {
                continue;
            }
            let visible = self.visible_enum_keys(imports, Some(current));
            for name in variants {
                let key = format!("{owner}::{name}");
                let has = |of: &&String| self.variant_tags.contains_key(&format!("{of}::{name}"));
                if self.variant_tags.contains_key(&key)
                    && !self.struct_field_names.contains_key(&key)
                    && !visible.iter().filter(has).any(|of| *of != owner)
                {
                    let values = self.payload_types.get(&key).map_or(0, Vec::len);
                    found.push((name, key, values));
                }
            }
        }
        found
    }
}
