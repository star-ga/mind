// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The constants of a project by their complete name, `crate.lib.K`.
//!
//! Lowering writes the value of a constant in place of its name. A bare name is not enough: two
//! modules may declare `K`, and the value of `K` may read a constant of its own module that the
//! reader declares too. Each value here names the constants of its module completely.

use std::borrow::Cow;
use std::cell::LazyCell;
use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::closures::node_children_mut;
use crate::eval::const_width::at_declared_width;
#[cfg(feature = "std-surface")]
use crate::eval::declared_width::narrow_scalar_kind;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::import_collision_gate::hidden_reads;
#[cfg(feature = "std-surface")]
use crate::ir::GlobalEnums;
#[cfg(feature = "std-surface")]
use crate::parser::import_words::Meant;
use crate::parser::import_words::Words;
use crate::project::module_table::ModuleTable;
use crate::project::one_read::Tree;
#[cfg(feature = "std-surface")]
use crate::qualified_enums::{GlobalGuard, ModuleGuard};

pub(crate) mod given;
pub(crate) mod inline;
pub(crate) mod number;
#[cfg(feature = "std-surface")]
mod variants;

/// The complete name of the constant `name` of the module `owner`.
pub(crate) fn key(owner: &str, name: &str) -> String {
    format!("{owner}.{name}")
}

/// The complete names of the constants `name` of the modules that the lowered one imports.
pub(crate) fn declared_by(name: &str) -> Vec<String> {
    let current = crate::qualified_enums::current_module_path();
    let targets = super::collision_targets(current.as_deref()).unwrap_or_default();
    let mut owners: Vec<String> = targets.into_iter().collect();
    owners.retain(|of| crate::ir::project_consts::project_const_value(&key(of, name)).is_some());
    keep_given(name, &mut owners, |owner| owner);
    owners.iter().map(|owner| key(owner, name)).collect()
}

/// Of several declarations of the constant `name`, by their modules: those that an import of the
/// lowered module gives out, else those of its imports without `pub`, else all.
fn keep_given<T>(name: &str, found: &mut Vec<T>, owner: impl Fn(&T) -> &String) {
    if found.len() < 2 {
        return;
    }
    let targets = import_targets();
    let of_import = |one: &T| targets.contains(owner(one));
    let out = |one: &T| {
        let kept = |table: &ModuleTable| table.is_unshown(owner(one), name);
        of_import(one) && !super::with(|table| table.is_some_and(kept))
    };
    if found.iter().any(out) {
        found.retain(out);
    } else if found.iter().any(of_import) {
        found.retain(of_import);
    }
}

/// The module that declares the constant `name`, where it is the only one of the project.
pub(crate) fn lone_owner(name: &str) -> Option<String> {
    crate::ir::project_consts::project_const_value(name)?;
    super::with(|table| {
        let symbols = table?.all_exported_symbol_refs();
        let mut owners = symbols.into_iter().filter(|(_, known)| *known == name);
        let (owner, _) = owners.next()?;
        owners.next().is_none().then(|| owner.to_string())
    })
}

/// Does a module that the lowered one imports declare the constant `name`? The bare names of
/// the project table are no answer: they hold the constants of every module.
pub(crate) fn imported(name: &str) -> bool {
    !declared_by(name).is_empty()
}

/// The module of the reference `lib.K` at `span`: `None` for a name that is written without its
/// module, `Some(None)` when the qualifier names no imported module.
#[cfg(feature = "std-surface")]
pub(crate) fn written_owner(span: crate::ast::Span, name: &str) -> Option<Option<String>> {
    match super::qualified_import_target(span, name, false) {
        Some(owner) => Some(Some(owner)),
        None => owner_at(span),
    }
}

/// `qualified_owner`, also for a constant behind a qualifier that is the last part of a module
/// path: the executable build records the module of such an import only with its imports.
#[cfg(feature = "std-surface")]
pub(crate) fn owner_at(span: Span) -> Option<Option<String>> {
    super::qualified_owner(span).map(|owner| owner.or_else(|| recorded_owner(span)))
}

#[cfg(feature = "std-surface")]
fn recorded_owner(span: Span) -> Option<String> {
    let current = crate::qualified_enums::current_module_path()?;
    let at = (span.start(), span.end());
    let written = super::QUALIFIED_CALL_IMPORTS.with(|cell| cell.borrow().get(&at).cloned());
    let (word, member, words) = written?;
    super::COLLISION_IMPORTS.with(|cell| {
        let map = cell.borrow();
        let owner = |path: &str| {
            let path: Vec<String> = path.split('.').map(str::to_string).collect();
            map.as_ref()
                .and_then(|map| map.get(&(current.clone(), path)))
        };
        let constant = |owner: &String| {
            crate::ir::project_consts::project_const_value(&key(owner, &member)).is_some()
        };
        match words.meant(&word, |path| owner(path).is_some_and(constant)) {
            Meant::One(path) => owner(path).filter(|found| constant(found)).cloned(),
            Meant::Two | Meant::Taken | Meant::Unknown => None,
        }
    })
}

/// `consts`, the constants of the module that is lowered, with each name that exactly one
/// module that it imports declares and exports: that one, and not the one of the project table.
/// A constant without `pub` counts only where no other import gives the name out.
pub(crate) fn for_reader(mut consts: BTreeMap<String, Node>) -> BTreeMap<String, Node> {
    let current = crate::qualified_enums::current_module_path();
    // Where the readers of an own constant have the number of its `abs`, `min` or `max`, this
    // module has it too: the call would bind a function of a file that it does not import.
    for (name, value) in consts.iter_mut().filter(|(_, v)| inline::calls_built_in(v)) {
        let complete = current.as_deref().map(|owner| key(owner, name));
        let given = complete.and_then(|name| crate::ir::project_consts::project_const_value(&name));
        if let Some(number) = given.filter(|given| !inline::calls(given)) {
            *value = number;
        }
    }
    let Some(targets) = super::collision_targets(current.as_deref()) else {
        return consts;
    };
    let mut found: BTreeMap<String, Vec<(&String, Node)>> = BTreeMap::new();
    for owner in &targets {
        let names = super::with(|table| {
            let module = table.and_then(|table| table.get(owner));
            module.map_or_else(Vec::new, |m| {
                m.exported.iter().chain(&m.withheld).cloned().collect()
            })
        });
        for name in names {
            let complete = key(owner, &name);
            if let Some(value) = crate::ir::project_consts::project_const_value(&complete) {
                found.entry(name).or_default().push((owner, value));
            }
        }
    }
    for (name, mut values) in found {
        keep_given(&name, &mut values, |(owner, _)| owner);
        let last = values.pop();
        if let (Some((_, value)), true) = (last, values.is_empty()) {
            consts.entry(name).or_insert(value);
        }
    }
    consts
}

/// The modules that the imports of the current module name, as [`for_reader`] takes them.
pub(crate) fn import_targets() -> BTreeSet<String> {
    let current = crate::qualified_enums::current_module_path();
    super::collision_targets(current.as_deref()).unwrap_or_default()
}

/// The visible symbols of `owner`, the module that is checked, with each constant that
/// [`for_reader`] gives it: one of its imports declares the name, also when another module does.
pub(crate) fn symbols(owner: Option<&str>) -> BTreeSet<String> {
    let mut names = super::visible_symbols(owner);
    names.extend(for_reader(BTreeMap::new()).into_keys());
    names
}

/// The declared type of the constant that `lib.K` names at `span`; the outer `None` for a name that
/// is written without its module.
#[cfg(feature = "std-surface")]
pub(crate) fn type_at(span: crate::ast::Span, name: &str) -> Option<Option<crate::ast::TypeAnn>> {
    let owner = written_owner(span, name)?;
    Some(owner.and_then(|owner| {
        if super::exports(&owner, name) == Some(false) && !super::withheld(&owner, name) {
            return None;
        }
        let types = crate::qualified_enums::imported_const_declared_types(name);
        let (_, ty) = types.iter().find(|(module, _)| *module == owner)?;
        Some(crate::qualified_enums::canonical_type_from(ty, &owner))
    }))
}

/// The declared types of the constants that the bare `name` of another module can mean, each with
/// its module.
pub(crate) fn bare_types(name: &str) -> Vec<(String, TypeAnn)> {
    let mut types = crate::qualified_enums::imported_const_declared_types(name);
    keep_given(name, &mut types, |(owner, _)| owner);
    types
}

/// The declared type of a constant of another module that is written without its module. `None` when
/// the modules do not agree on it.
#[cfg(feature = "std-surface")]
pub(crate) fn bare_type(name: &str) -> Option<crate::ast::TypeAnn> {
    let mut types = bare_types(name)
        .into_iter()
        .map(|(owner, ty)| crate::qualified_enums::canonical_type_from(&ty, &owner));
    let first = types.next()?;
    types.all(|ty| ty == first).then_some(first)
}

type Declared<'a> = (&'a str, Option<&'a TypeAnn>, &'a Node);

fn declared<'a>(items: &'a [Node], out: &mut Vec<Declared<'a>>) {
    for item in items {
        match item {
            Node::Const {
                name, ty, value, ..
            } => out.push((name, ty.as_ref(), value)),
            Node::Block { stmts, .. } => declared(stmts, out),
            _ => {}
        }
    }
}

fn complete(node: &mut Node, name_of: &dyn Fn(&str, Span) -> Option<String>) {
    if let Node::Lit(Literal::Ident(name), span) = node {
        if let Some(complete) = name_of(name, *span) {
            *name = complete;
        }
    }
    for child in node_children_mut(node) {
        complete(child, name_of);
    }
}

/// The names of the structs that have several layouts in the project, by the names of the fields.
fn several_layouts<M: Tree>(parsed: &[(String, M)]) -> BTreeSet<&str> {
    fn walk<'a>(
        items: &'a [Node],
        seen: &mut BTreeMap<&'a str, Vec<&'a str>>,
        several: &mut BTreeSet<&'a str>,
    ) {
        for item in items {
            match item {
                Node::StructDef { name, fields, .. } => {
                    let fields: Vec<&str> = fields.iter().map(|f| f.name.as_str()).collect();
                    if *seen.entry(name).or_insert_with(|| fields.clone()) != fields {
                        several.insert(name);
                    }
                }
                Node::Block { stmts, .. } => walk(stmts, seen, several),
                _ => {}
            }
        }
    }
    let (mut seen, mut several) = (BTreeMap::new(), BTreeSet::new());
    for (_, module) in parsed {
        walk(&module.borrow().items, &mut seen, &mut several);
    }
    several
}

/// A literal of such a struct in a value of a constant is of the struct that its module means, by
/// `layout`. The value is lowered where the constant is read, and the reader may have another one
/// of that name.
fn own_layouts(node: &mut Node, layout: &dyn Fn(&str) -> Option<String>) {
    if let Node::StructLit { name, .. } = node {
        if let Some(complete) = layout(name) {
            *name = complete;
        }
    }
    for child in node_children_mut(node) {
        own_layouts(child, layout);
    }
}

/// Is `ty` written with a name that the aliases of the module do not read to a narrow type?
#[cfg(feature = "std-surface")]
fn names_a_type(aliases: &LocalTypeAliases, ty: Option<&TypeAnn>) -> bool {
    ty.is_some_and(|ty| {
        let read = aliases.resolve(ty);
        matches!(read, TypeAnn::Named(_)) && narrow_scalar_kind(&read).is_none()
    })
}

/// The literal of the number that `value`, written with numbers only, holds.
fn worked_out(value: &Node) -> Option<Node> {
    let (number, _) = number::of(value, &mut |_, _| None)?;
    Some(Node::Lit(Literal::Int(number), value.span()))
}

/// Add each constant of `parsed` to `values` under its complete name, and give the bare names of
/// `values` the value of the first declaration that is not `hidden` (module and name).
pub(in crate::project) fn add<M: Tree>(
    parsed: &[(String, M)],
    values: &mut BTreeMap<String, Node>,
    hidden: &BTreeSet<(String, String)>,
) {
    let modules: Vec<_> = parsed
        .iter()
        .map(|(owner, module)| {
            let module: &Module = module.borrow();
            let mut found = Vec::new();
            declared(&module.items, &mut found);
            (owner, module, found)
        })
        .collect();
    let known: BTreeSet<String> = modules
        .iter()
        .flat_map(|(owner, _, found)| found.iter().map(move |(name, ..)| key(owner, name)))
        .collect();
    let mut bare = BTreeSet::new();
    #[cfg(feature = "std-surface")]
    let project = LazyCell::new(|| crate::project::build_global_enums(parsed));
    let several = several_layouts(parsed);
    let given = given::Imports::new(parsed);
    for (owner, module, found) in modules {
        // Asked for the first name that is written with its module.
        let words = LazyCell::new(|| Words::of(module));
        // `lib.K` is the constant of `lib`, also where this module has a `K` of its own.
        let name_of = |name: &str, span: Span| {
            let mut written = module.spelling.call_qualifiers.iter();
            let Some((_, lib)) = written.find(|(at, _)| *at == span) else {
                return Some(key(owner, name)).filter(|name| known.contains(name));
            };
            let lib = lib.replace("::", ".");
            let found = given.of_word(owner, &words, &lib, name);
            found.filter(|name| known.contains(name))
        };
        let aliases = LocalTypeAliases::new(&module.items);
        #[cfg(feature = "std-surface")]
        let enums = variants::enums_of(module);
        for (name, ty, value) in found {
            // The module itself binds a bare `max` to one that another module of the project
            // shows, imported or not, so its reader must not compute the one of the language.
            let taken = |call: &str| {
                let mut own = parsed.iter().filter(|(path, _)| !path.starts_with("std."));
                given.function(owner, &module.items, call)
                    || own.any(|(_, m)| given::shows_function(&m.borrow().items, call))
            };
            let written = inline::value(module, value, &taken);
            let mut value = written.unwrap_or_else(|| value.clone());
            // A bare name that the module has from an import is the constant of that module,
            // not one of the reader. A name that the value binds at its place stays bare.
            let hidden_here = hidden_reads(&value);
            complete(&mut value, &|name, span| {
                let written = &module.spelling.call_qualifiers;
                let qualified = written.iter().any(|(at, _)| *at == span);
                if !qualified && hidden_here.contains(&(span.start(), span.end())) {
                    return None;
                }
                name_of(name, span).or_else(|| {
                    if qualified {
                        return None;
                    }
                    // Where they give several values, the reader of the constant is refused.
                    let givers = given.constants(owner, &module.items, name);
                    let (giver, _) = givers.first()?;
                    Some(key(giver, name)).filter(|name| known.contains(name))
                })
            });
            #[cfg(feature = "std-surface")]
            variants::qualify(&mut value, owner, &enums, &project);
            own_layouts(&mut value, &|wanted| {
                let contested = several.contains(wanted);
                contested.then(|| given.structure(owner, &module.items, wanted))?
            });
            // A reader has the value that the declared width holds, as the module itself does.
            // An alias of another module is read with the registry of the project.
            #[cfg(feature = "std-surface")]
            let _registry = names_a_type(&aliases, ty).then(|| {
                let registry = GlobalEnums::clone(&project);
                let module = ModuleGuard::install(owner.clone());
                (GlobalGuard::install(registry), module)
            });
            let value = {
                let _aliases = aliases.install();
                match at_declared_width(&value, ty) {
                    // The checks read the number of a constant: where it can be told, it
                    // stands in the table in place of the cast.
                    Cow::Owned(cast) => worked_out(&cast).unwrap_or(cast),
                    Cow::Borrowed(value) => value.clone(),
                }
            };
            let shown = !hidden.contains(&(owner.clone(), name.to_string()));
            if shown && values.contains_key(name) && bare.insert(name) {
                values.insert(name.to_string(), value.clone());
            }
            values.insert(key(owner, name), value);
        }
    }
}
