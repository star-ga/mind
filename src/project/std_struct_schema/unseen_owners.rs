// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a bare type name means in each module, where the program has several types of that name:
//! structs, enums and aliases.

#[cfg(feature = "cross-module-imports")]
use std::collections::BTreeSet;

#[cfg(feature = "cross-module-imports")]
use super::{own_type, user};
#[cfg(feature = "cross-module-imports")]
use crate::project::sources::module_names::is_root;
#[cfg(feature = "cross-module-imports")]
use crate::{ast::TypeAnn, qualified_enums::Registry};

/// What stands in the name of a struct that nobody can tell between the written name and its module.
const UNSEEN: &str = " (not seen in ";

/// The name of a struct that `module` writes as `name` and does not see. No struct has it, so a
/// read is refused.
#[cfg(feature = "cross-module-imports")]
fn unseen(name: &str, module: &str) -> String {
    let module = module.strip_prefix("crate.").unwrap_or(module);
    let module = if module == "crate" { "main" } else { module };
    format!("{name}{UNSEEN}{})", module.replace('.', "/"))
}

/// The written name and the module of a name that [`super::own_layouts`] gave to a struct that
/// nobody can tell; `None` for the name of a struct.
pub(crate) fn unseen_parts(name: &str) -> Option<(&str, String)> {
    let (name, module) = name.strip_suffix(')')?.split_once(UNSEEN)?;
    Some((name, module.replace('/', ".")))
}

/// What the mark of [`unseen_owners`] gives for the bare `name`, written in `module`.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn marked(layouts: &BTreeSet<String>, module: &str, name: &str) -> Option<String> {
    let mark = format!("{module}>{name}>");
    let next = layouts.range(mark.clone()..).next()?;
    next.strip_prefix(&mark).map(str::to_string)
}

/// The struct of `layouts` behind the alias `name` of the module `owner`: `lib.Name` in a file that
/// imports it.
#[cfg(feature = "cross-module-imports")]
pub(super) fn behind(layouts: &BTreeSet<String>, owner: &str, name: &str) -> Option<String> {
    marked(layouts, owner, name).filter(|key| layouts.contains(key))
}

/// The structs of std that a file names without an import: a text, a list and a map have them.
#[cfg(feature = "cross-module-imports")]
const EVERYWHERE: [&str; 3] = ["Map", "String", "Vec"];

/// The types with the bare `name` whose values the program can hold: its own ones, and a struct of
/// std when a file imports what gives it.
#[cfg(feature = "cross-module-imports")]
fn held(layouts: &BTreeSet<String>, registry: &Registry, name: &str) -> Vec<String> {
    let named = |key: &&String| {
        !key.contains(['!', '>']) && key.rsplit_once('.').is_some_and(|(_, tail)| tail == name)
    };
    let structs = layouts.iter().filter(named);
    let structs = structs.filter(|key| user(key) || registry.reaches_std(key));
    let others = registry.enums_and_aliases().filter(named);
    structs.chain(others).cloned().collect()
}

/// The type that a program writes for the bare `name` that a module does not see: the ones of
/// other modules, else those of std. And whether the main file has one, which no file can name.
#[cfg(feature = "cross-module-imports")]
pub(crate) fn choices(enums: &crate::ir::GlobalEnums, name: &str) -> (Vec<String>, bool) {
    let mut all = held(&enums.owned_layouts, &enums.qualified, name);
    let of_main = |key: &String| key.rsplit_once('.').is_none_or(|(owner, _)| is_root(owner));
    let main = all.iter().any(of_main);
    all.retain(|key| !of_main(key));
    all.sort();
    let (own, std): (Vec<String>, Vec<String>) = all.into_iter().partition(|key| user(key));
    (if own.is_empty() { std } else { own }, main)
}

/// A mark `module>Name>type` for each name of `several`: what `module` means by it, the struct of
/// `layouts` or, for any other type, the name itself. A name that the module does not see has no
/// owner: a value of it comes from another module, and neither the imports nor the reader say from
/// which one. Where the program can hold one such type only, it is that one, and no mark is written.
#[cfg(feature = "cross-module-imports")]
pub(super) fn unseen_owners(
    layouts: &BTreeSet<String>,
    several: &BTreeSet<String>,
    registry: &Registry,
) -> Vec<String> {
    let names = several.iter().filter(|name| {
        let held = held(layouts, registry, name);
        let meant: BTreeSet<String> = held.iter().map(|key| registry.behind_alias(key)).collect();
        meant.len() > 1
    });
    let of_std = |name: &str| {
        let of = |key: &&String| !user(key) && key.ends_with(&format!(".{name}"));
        let known = EVERYWHERE.contains(&name);
        known.then(|| layouts.iter().find(of)).flatten().cloned()
    };
    let names: Vec<(&String, Option<String>)> = names.map(|name| (name, of_std(name))).collect();
    let modules = registry.module_imports.keys();
    let mut marks = Vec::new();
    for module in modules.filter(|module| user(module)) {
        let imports = &registry.module_imports[module];
        for (name, known) in &names {
            let source = registry.meaning_of(name, module);
            let meant = source
                .as_deref()
                .map(|source| registry.behind_alias(source));
            let owner = match meant {
                // An alias of the module stands before a struct that it imports.
                Some(key) if Some(&key) != source.as_ref() && layouts.contains(&key) => key,
                Some(_) if source.as_deref().is_some_and(|key| !layouts.contains(key)) => {
                    name.to_string()
                }
                meant => {
                    match own_type(layouts, module, imports, &TypeAnn::Named(name.to_string())) {
                        TypeAnn::Named(key) if key != **name => key,
                        _ => (meant.or_else(|| known.clone()))
                            .unwrap_or_else(|| unseen(name, module)),
                    }
                }
            };
            marks.push(format!("{module}>{name}>{owner}"));
        }
    }
    marks
}
