// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! When two files are the same module: they give each program one value.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use super::declared_imports;
use super::dep_imports::{Package, declared, names_in};
use crate::ast::Node;
use crate::fmt::keeps_program;
use crate::fmt::tokens::tokens;
use crate::parser::trivia::blank_comments;
use crate::project::one_read;
use crate::project::sources::free_names::free_names;
use crate::type_checker::nerve_walk;

/// The words of `text` without its comments.
fn words_of(text: &str) -> Vec<&str> {
    tokens(text).map(|(_, word)| word).collect()
}

/// The same words and the same tree. A line break or a comment may differ; a line break that
/// ends a statement gives another tree.
pub(super) fn same_code(text: &str, second: &str) -> bool {
    let (text, second) = (blank_comments(text), blank_comments(second));
    words_of(&text) == words_of(&second) && keeps_program(&text, &second).is_ok()
}

/// Two files with one code give each program one value, when it reads no module of a package and
/// no name of another file of the package `own`: another file may give that name here.
pub(super) fn same_module(one: &Path, other: &Path, own: &Package<'_>) -> bool {
    let (Ok(text), Ok(second)) = (fs::read_to_string(one), fs::read_to_string(other)) else {
        return false;
    };
    let of_std = |path: &Vec<String>| path.first().is_some_and(|first| first == "std");
    if !same_code(&text, &second)
        || !declared_imports(&one_read::source(one, &text))
            .iter()
            .all(of_std)
    {
        return false;
    }
    let Ok(module) = crate::parser::parse(&text) else {
        return false;
    };
    let mut here = BTreeSet::new();
    declared(&module.items, &mut here);
    let of_package = names_in(own.keys.values().copied());
    let mut reads = free_names(&module).into_iter();
    reads.all(|(_, name)| here.contains(name) || !of_package.contains(name))
}

/// Does the code of the item `name` read no other name and call no method? Then it gives one value
/// in each file.
fn is_closed(code: &str, name: &str) -> bool {
    let Ok(module) = crate::parser::parse(code) else {
        return false;
    };
    let mut methods = false;
    for item in &module.items {
        nerve_walk::walk(item, &mut |node| {
            methods |= matches!(node, Node::MethodCall { .. });
        });
    }
    let mut reads = free_names(&module).into_iter();
    !methods && reads.all(|read| read == (None, name))
}

/// The code of each item of `file` that [`is_closed`], by name. An attribute can give the item more
/// than its code says, and so can the methods of a type.
pub(super) fn closed_items(file: &Path) -> BTreeMap<String, String> {
    let text = fs::read_to_string(file).unwrap_or_default();
    let Ok(module) = crate::parser::parse(&text) else {
        return BTreeMap::new();
    };
    let has_methods = |name: &String| {
        let mut items = module.items.iter();
        items.any(|item| matches!(item, Node::ImplBlock { type_name, .. } if type_name == name))
    };
    let mut closed = BTreeMap::new();
    for item in &module.items {
        let (name, attrs) = match item {
            Node::FnDef(fd, _) => (&fd.name, &fd.attrs),
            Node::Const { name, attrs, .. }
            | Node::StructDef { name, attrs, .. }
            | Node::EnumDef { name, attrs, .. }
            | Node::TypeAlias { name, attrs, .. } => (name, attrs),
            _ => continue,
        };
        let span = item.span();
        let code = text.get(span.start()..span.end()).unwrap_or_default();
        if attrs.is_empty() && !has_methods(name) && is_closed(code, name) {
            closed.insert(name.clone(), code.to_string());
        }
    }
    closed
}

/// The functions that `file` declares.
pub(super) fn functions_of(file: &Path) -> BTreeSet<String> {
    fn add(items: &[Node], out: &mut BTreeSet<String>) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => {
                    out.insert(fd.name.clone());
                }
                Node::Block { stmts, .. } => add(stmts, out),
                _ => {}
            }
        }
    }
    let mut names = BTreeSet::new();
    let text = fs::read_to_string(file).unwrap_or_default();
    if let Ok(module) = crate::parser::parse(&text) {
        add(&module.items, &mut names);
    }
    names
}
