// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number function that is written with its std module: `std.math.abs(x)`, `math.abs(x)`. The
//! module has no source, and the parser folds the call to `abs(x)`, which a function of the
//! program could answer. [`named`] puts the module back into the name of the call.

mod given;

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use super::{declared, find};
use crate::ast::{Module, Node, Span};
use crate::eval::closures::parts_mut;
use crate::parser::import_words::{Meant, Words};
use crate::project::active_module_table::qualified::written_path;
use crate::project::active_module_table::{
    Guard, ResolvedImportMap, ResolvedImportsGuard, lookup_visible_fn_owned, resolve_import,
};
use crate::project::module_table::ModuleTable;
use crate::project::one_read::Tree;
use crate::project::stdlib::{BUILTIN_STD_MODULES, std_source};
use crate::qualified_enums::ModuleGuard;
use crate::type_checker::nerve_walk::{any, walk};

type At = (usize, usize);

fn at(span: &Span) -> At {
    (span.start(), span.end())
}

/// Is `path` a std module whose functions the compiler makes?
pub(super) fn no_source(path: &str) -> bool {
    BUILTIN_STD_MODULES.contains(&path) && std_source(path).is_none()
}

/// [`no_source`], and no file of the root package stands for the module.
pub(crate) fn is_module(path: &str) -> bool {
    let owner = crate::qualified_enums::current_module_path();
    let words: Vec<String> = path.split('.').map(str::to_string).collect();
    no_source(path) && resolve_import(owner.as_deref(), &words).is_none()
}

/// Is `name` a function of such a std module?
pub(crate) fn gives(path: &str, name: &str) -> bool {
    let known = || crate::type_checker::resolve::BARE_BUILTINS.contains(&name);
    is_module(path) && (find(name).is_some() || known())
}

/// Is the function that a file sees as the bare `name` one of std? `None` when it sees none.
pub(crate) fn seen(name: &str) -> Option<bool> {
    let owner = crate::qualified_enums::current_module_path();
    let (of, _) = lookup_visible_fn_owned(owner.as_deref(), name)?;
    Some(of.is_some_and(|of| of.starts_with("std.")))
}

/// Is the bare call `name` in this file the number function of std, as no function is seen?
pub(crate) fn unseen(name: &str) -> bool {
    find(name).is_some() && seen(name).is_none()
}

/// Does `module` write a number function with such a std module? Where another import shares the
/// word, the answer without the module table is yes.
pub(super) fn calls_one(module: &Module) -> bool {
    let places = written(module);
    let file = Words::of(module);
    let meant = |word: &str| file.meant(&word.replace("::", "."), no_source);
    let mut words = places.iter().map(|(_, word)| meant(word));
    words.any(|meant| matches!(meant, Meant::One(path) if no_source(path)))
}

/// The place and the written module of each number function, in a file that imports such a module.
fn written(module: &Module) -> Vec<(Span, &str)> {
    let import = |n: &Node| matches!(n, Node::Import { path, .. } if no_source(&path.join(".")));
    let words = &module.spelling.call_qualifiers;
    if words.is_empty() || !module.items.iter().any(|item| any(item, &import)) {
        return Vec::new();
    }
    let mut numbers = BTreeSet::new();
    for item in &module.items {
        walk(item, &mut |node| match node {
            Node::Call { callee, span, .. } if find(callee).is_some() => {
                numbers.insert(at(span));
            }
            _ => {}
        });
    }
    let words = words.iter().map(|(span, word)| (*span, word.as_str()));
    words
        .filter(|(span, _)| numbers.contains(&at(span)))
        .collect()
}

/// `module` with the whole name in each such call, and with the word of the module that gives the
/// function in each call that another import of std gives; `None` without one.
pub(crate) fn named(module: &Module) -> Option<Module> {
    let worded = given::reworded(module);
    whole_names(worded.as_ref().unwrap_or(module)).or(worded)
}

/// [`named`] for the number functions of the compiler. A name that an import of std gives and the
/// file does not stays, as `pow` of std.detmath beside `import std.math;`.
fn whole_names(module: &Module) -> Option<Module> {
    let places = written(module);
    if places.is_empty() {
        return None;
    }
    let _file = crate::type_checker::cross_module_types::seen::file_scope(module);
    let places = places.iter().filter_map(|(span, _)| {
        let path = written_path(*span).filter(|path| is_module(path))?;
        Some((at(span), path))
    });
    let places: BTreeMap<At, String> = places.collect();
    let mut own = BTreeSet::new();
    declared(&module.items, &mut own);
    let of_std = |name: &str| !own.contains(name) && seen(name) == Some(true);
    let (mut out, mut done) = (module.clone(), BTreeSet::new());
    for item in &mut out.items {
        write(item, &places, &of_std, &mut done);
    }
    let words = &mut out.spelling.call_qualifiers;
    words.retain(|(span, _)| !done.contains(&at(span)));
    (!done.is_empty()).then_some(out)
}

/// The modules `parsed` of a program for the tables of its constants, each [`named`] as it is
/// where it is compiled: with `table`, and with the `imports` that a captured project has. The
/// value of a constant is lowered in its reader, which knows no word of the constant's module.
pub(crate) fn all_named<'a, M: Tree>(
    table: &ModuleTable,
    imports: Option<&ResolvedImportMap>,
    parsed: &'a [(String, M)],
) -> Cow<'a, [(String, M)]> {
    if !parsed.iter().any(|(_, module)| asks(module.borrow())) {
        return Cow::Borrowed(parsed);
    }
    let _table = Guard::install_legacy(table.clone());
    let _imports = imports.map(|imports| ResolvedImportsGuard::install(imports.clone()));
    all_named_here(parsed)
}

/// Has `module` a constant, and such a call?
fn asks(module: &Module) -> bool {
    let constant = |node: &Node| matches!(node, Node::Const { .. });
    !written(module).is_empty() && module.items.iter().any(|item| any(item, &constant))
}

/// [`all_named`] with the table of the program that is compiled now.
pub(crate) fn all_named_here<M: Tree>(parsed: &[(String, M)]) -> Cow<'_, [(String, M)]> {
    if !parsed.iter().any(|(_, module)| asks(module.borrow())) {
        return Cow::Borrowed(parsed);
    }
    let named = parsed.iter().map(|(path, module)| {
        let _reader = ModuleGuard::install(path.clone());
        let tree: &Module = module.borrow();
        let whole = asks(tree).then(|| named(tree)).flatten();
        (path.clone(), whole.map_or_else(|| module.clone(), M::from))
    });
    Cow::Owned(named.collect())
}

fn write(
    node: &mut Node,
    places: &BTreeMap<At, String>,
    of_std: &dyn Fn(&str) -> bool,
    done: &mut BTreeSet<At>,
) {
    if let Node::Call { callee, span, .. } = node {
        if let Some(module) = places.get(&at(span)).filter(|_| !of_std(callee)) {
            *callee = format!("{module}.{callee}");
            done.insert(at(span));
        }
    }
    for part in parts_mut(node) {
        write(part, places, of_std, done);
    }
}
