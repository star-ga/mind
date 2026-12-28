// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! When two files are the same module: they give each program one value.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use super::declared_imports;
use super::dep_imports::{Package, declared, names_in};
use crate::ast::Node;
use crate::fmt::keeps_program;
use crate::fmt::tokens::tokens;
use crate::parser::trivia::blank_comments;
use crate::project::sources::free_names::free_names;

/// The words of `text` without its comments.
fn words_of(text: &str) -> Vec<&str> {
    tokens(text).map(|(_, word)| word).collect()
}

/// The same words and the same tree. A line break or a comment may differ; a line break that
/// ends a statement gives another tree.
fn same_code(text: &str, second: &str) -> bool {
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
    if !same_code(&text, &second) || !declared_imports(&text).iter().all(of_std) {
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
