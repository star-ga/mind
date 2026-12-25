// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! What a written type name means in one module.

use std::collections::BTreeSet;

use super::super::without_spans;
use super::super::world::World;
use crate::ast::Node;
use crate::type_checker::nerve_walk;

/// What each type name in `text`, a part of the module `path`, means there. `None` where one of
/// them can not be seen.
pub(super) fn types(world: &World, path: &str, text: &str) -> Option<Vec<String>> {
    of_text(world, path, text, &mut Vec::new())
}

fn of_text(world: &World, path: &str, text: &str, trail: &mut Vec<String>) -> Option<Vec<String>> {
    let marks = ["Named(\"", "Generic { name: \""];
    let names = marks.iter().flat_map(|mark| text.split(mark).skip(1));
    names
        .filter_map(|rest| rest.split('"').next())
        .map(|name| meaning_of_type(world, path, name, trail))
        .collect()
}

/// What the type `name`, written in the module `path`, means: its declaration, or for a name that
/// no module of the program declares, the name itself.
fn meaning_of_type(
    world: &World,
    path: &str,
    name: &str,
    trail: &mut Vec<String>,
) -> Option<String> {
    let written = name.replace("::", ".");
    let (bare, starts) = match written.rsplit_once('.') {
        // `c.T`: the module that the word `c` names among the imports of `path`.
        Some((word, bare)) => (bare, vec![behind_word(world, path, word)?]),
        None => {
            let mut starts = vec![path.to_string()];
            starts.extend(imports(world, path, false));
            (written.as_str(), starts)
        }
    };
    let Some((from, declared)) = declaration(world, starts, bare) else {
        let mut all = world.units.keys();
        let declared = all.any(|path| declared_in(world, path, bare).is_some());
        return (!declared && !written.contains('.')).then(|| written.clone());
    };
    let key = format!("{from}::{bare}");
    if trail.contains(&key) {
        return Some(format!("again {bare}"));
    }
    if trail.len() > 8 {
        return None;
    }
    trail.push(key);
    let inner = of_text(world, &from, &declared, trail);
    trail.pop();
    Some(format!("{declared} {:?}", inner?))
}

/// The module that each import of `path` names, only the `pub` ones if `public`.
fn imports(world: &World, path: &str, public: bool) -> Vec<String> {
    let mut written: Vec<&[String]> = Vec::new();
    if let Some(unit) = world.units.get(path) {
        for item in &unit.module.items {
            nerve_walk::walk(item, &mut |node| {
                let Node::Import {
                    path,
                    public: given,
                    ..
                } = node
                else {
                    return;
                };
                if *given || !public {
                    written.push(path);
                }
            });
        }
    }
    let target = |import: &[String]| {
        // `use c.T` names the item: the module is one part up.
        let above = &import[..import.len().saturating_sub(1)];
        let whole = world.target(path, import);
        let found = whole.or_else(|| {
            let part = !above.is_empty();
            part.then(|| world.target(path, above)).flatten()
        });
        found.map(str::to_string)
    };
    written.into_iter().filter_map(target).collect()
}

/// The one module that `word` names in `path`: an import of it by alias, whole path or last part.
fn behind_word(world: &World, path: &str, word: &str) -> Option<String> {
    let mut found = BTreeSet::new();
    if let Some(unit) = world.units.get(path) {
        for item in &unit.module.items {
            nerve_walk::walk(item, &mut |node| {
                let Node::Import {
                    path: import,
                    alias,
                    ..
                } = node
                else {
                    return;
                };
                let meant = alias.as_deref() == Some(word)
                    || import.join(".") == word
                    || import.last().is_some_and(|last| last == word);
                if meant {
                    found.extend(world.target(path, import).map(str::to_string));
                }
            });
        }
    }
    if found.is_empty() {
        let whole: Vec<String> = word.split('.').map(str::to_string).collect();
        found.extend(world.target(path, &whole).map(str::to_string));
    }
    found.pop_first().filter(|_| found.is_empty())
}

/// The declaration of the type `name` in the first of `starts` that has it, also one that such a
/// module gives on by `pub import`, with the module.
fn declaration(world: &World, mut starts: Vec<String>, name: &str) -> Option<(String, String)> {
    let mut at = 0;
    while at < starts.len() {
        let path = starts[at].clone();
        at += 1;
        if let Some(declared) = declared_in(world, &path, name) {
            return Some((path, declared));
        }
        for next in imports(world, &path, true) {
            if !starts.contains(&next) {
                starts.push(next);
            }
        }
    }
    None
}

fn declared_in(world: &World, path: &str, name: &str) -> Option<String> {
    let mut found = None;
    for item in &world.units.get(path)?.module.items {
        nerve_walk::walk(item, &mut |node| {
            let declared = match node {
                Node::TypeAlias {
                    name: n, target, ..
                } if n == name => format!("{target:?}"),
                Node::StructDef {
                    name: n, fields, ..
                } if n == name => format!("struct {fields:?}"),
                Node::EnumDef {
                    name: n, variants, ..
                } if n == name => format!("enum {variants:?}"),
                _ => return,
            };
            found.get_or_insert(declared);
        });
    }
    found.map(without_spans)
}
