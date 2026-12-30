// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One name, two declarations: the tree keeps both, and each pass took the one that it met.
//!
//! A file, each `module` block and each block of a function has one list of names for its items of
//! every kind. The parameters of a function, the fields of a struct and of a variant, and the
//! functions of an `impl` have a list each. `true` and `false` are literals wherever they are read,
//! so neither is a name.
//!
//! Two enums and two aliases of one name in a file are built, as in release 0.10.8: a variant is
//! told by its declaration, and the last alias stands in each place. They have a warning (`later`).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};

use super::{Node, Refusal, Span};
use crate::ast::Param;
#[cfg(feature = "std-surface")]
use crate::diagnostics::judged;
#[cfg(feature = "std-surface")]
use crate::type_checker::nerve_walk::walk;

const TWICE: &str = "E2720";
const KEYWORD: &str = "E1007";

thread_local! {
    /// Several files stand in one text: each was judged alone, and its private names are its own.
    static JOINED: Cell<bool> = const { Cell::new(false) };
}

/// From here on this thread parses the joined files of a native build. The build has a rule of
/// its own for a name of two files.
#[cfg(feature = "std-surface")]
pub(crate) fn of_joined_files() {
    JOINED.set(true);
}

/// What an item declares: a word for the message, and the text that a second declaration of the
/// same kind may repeat.
#[derive(Clone, Copy)]
struct Item<'a> {
    kind: &'static str,
    span: Span,
    node: &'a Node,
}

/// The items of a file, and those of each block in it.
pub(super) fn check(items: &[Node], src: &str, found: &mut Vec<Refusal>) {
    if JOINED.get() {
        return;
    }
    for node in items {
        if let Node::Block { stmts, .. } = node {
            check(stmts, src, found);
        }
    }
    list_of(items, src, false, found);
}

/// The second enums and aliases that this release builds, each with its warning. A function has no
/// enum of its own.
#[cfg(feature = "std-surface")]
pub(crate) fn later(items: &[Node], src: &str) -> Vec<(Span, String)> {
    let mut found = Vec::new();
    let mut list = |statements: &[Node]| {
        let two = seconds(statements).into_iter();
        found.extend(two.filter(|(_, a, b)| built(a, b)).map(|(name, a, b)| {
            let message = message(name, &a, &b, src);
            (b.span, judged(false, message, TWICE).0)
        }));
    };
    list(items);
    let words = |word: &str| src.matches(word).nth(1).is_some();
    if words("type ") || words("enum ") {
        for item in items {
            walk(item, &mut |node| match node {
                Node::FnDef(function, _) => list(&function.body),
                Node::Closure(closure, _) => list(&closure.body),
                _ => super::lists(node).into_iter().for_each(&mut list),
            });
        }
    }
    found
}

/// Does this release build both declarations? Release 0.10.8 did.
fn built(first: &Item<'_>, second: &Item<'_>) -> bool {
    let two = (first.node, second.node);
    let of_types = matches!(two, (Node::EnumDef { .. }, Node::EnumDef { .. }))
        || matches!(two, (Node::TypeAlias { .. }, Node::TypeAlias { .. }));
    cfg!(feature = "std-surface") && of_types
}

fn message(name: &str, first: &Item<'_>, second: &Item<'_>, src: &str) -> String {
    let line = src[..first.span.start()].matches('\n').count() + 1;
    format!(
        "`{name}` is declared two times: as {} here and as {} in line {line}; give one of them \
         another name",
        second.kind, first.kind
    )
}

/// The declarations of one list: of a file, or of the statements of one block of a function (`inner`).
pub(super) fn list_of(items: &[Node], src: &str, inner: bool, found: &mut Vec<Refusal>) {
    for node in items {
        fields(node, found);
        for (name, _, span) in declared(node) {
            keyword(name, span, found);
        }
    }
    for (name, first, second) in seconds(items) {
        let of_enums = matches!(second.node, Node::EnumDef { .. });
        if !built(&first, &second) || inner && of_enums {
            found.push((second.span, TWICE, message(name, &first, &second, src)));
        }
    }
}

/// Each declaration of a name that the list has already, with the first one of that name.
fn seconds(items: &[Node]) -> Vec<(&str, Item<'_>, Item<'_>)> {
    let mut names: BTreeMap<&str, Item<'_>> = BTreeMap::new();
    let mut found = Vec::new();
    for node in items {
        for (name, kind, span) in declared(node) {
            let item = Item { kind, span, node };
            match names.get(name) {
                None => drop(names.insert(name, item)),
                Some(first) if !allowed(first, &item) => found.push((name, *first, item)),
                Some(_) => {}
            }
        }
    }
    found
}

/// The names that an item gives to its file.
fn declared(node: &Node) -> Vec<(&str, &'static str, Span)> {
    match node {
        Node::FnDef(function, span) => vec![(&function.name, "a function", *span)],
        Node::Const { name, span, .. } | Node::ExternConst { name, span, .. } => {
            vec![(name, "a constant", *span)]
        }
        Node::StructDef { name, span, .. } => vec![(name, "a struct", *span)],
        Node::EnumDef { name, span, .. } => vec![(name, "an enum", *span)],
        Node::TypeAlias { name, span, .. } => vec![(name, "a type alias", *span)],
        Node::TraitDef { name, span, .. } => vec![(name, "a trait", *span)],
        Node::ExternBlock { fns, span, .. } => {
            let names = fns.iter();
            names
                .map(|f| (f.name.as_str(), "an external function", *span))
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Two external functions of one name are one function, and an alias may repeat its target. Two
/// structs, two constants (`E2035`) and two traits (`E2700`) have a rule of their own.
//
// shortcut: two items of two kinds are taken, for each use says which one it means; release 0.11
// refuses them, because a module has one list of names.
fn allowed(first: &Item<'_>, second: &Item<'_>) -> bool {
    match (first.node, second.node) {
        (Node::ExternBlock { .. }, Node::ExternBlock { .. }) => true,
        (Node::FnDef(..) | Node::ExternBlock { .. }, Node::FnDef(..))
        | (Node::FnDef(..), Node::ExternBlock { .. }) => false,
        (Node::TypeAlias { target: a, .. }, Node::TypeAlias { target: b, .. }) => a == b,
        (Node::EnumDef { variants: a, .. }, Node::EnumDef { variants: b, .. }) => {
            let shape = |all: &[crate::ast::EnumVariant]| {
                let parts = all.iter();
                let parts = parts.map(|v| {
                    let fields = (v.payload.clone(), v.field_names.clone());
                    (v.name.clone(), v.number, fields)
                });
                parts.collect::<Vec<_>>()
            };
            shape(a) == shape(b)
        }
        _ => true,
    }
}

fn keyword(name: &str, span: Span, found: &mut Vec<Refusal>) {
    if matches!(name, "true" | "false") {
        let message = format!("`{name}` is a keyword and no name: write another name here");
        found.push((span, KEYWORD, message));
    }
}

/// The fields of a struct and of each variant of an enum.
fn fields(node: &Node, found: &mut Vec<Refusal>) {
    match node {
        Node::StructDef { fields, .. } => {
            let names = fields.iter().map(|f| (f.name.as_str(), f.span));
            list("fields", names, found);
        }
        Node::EnumDef { variants, span, .. } => {
            for variant in variants {
                let names = variant.field_names.iter().map(|f| (f.as_str(), *span));
                list("fields", names, found);
            }
        }
        _ => {}
    }
}

/// The parameters of a function and of a closure, the functions of an `impl`, and the names that a
/// statement binds.
pub(super) fn parts(node: &Node, found: &mut Vec<Refusal>) {
    let of_params = |params: &[Param], found: &mut Vec<Refusal>| {
        let names = params.iter().map(|p| (p.name.as_str(), p.span));
        names.clone().for_each(|(n, at)| keyword(n, at, found));
        list("parameters", names, found);
    };
    match node {
        Node::FnDef(function, _) => of_params(&function.params, found),
        Node::Closure(closure, _) => of_params(&closure.params, found),
        Node::ImplBlock { methods, .. } => {
            let names = methods.iter().filter_map(|m| match m {
                Node::FnDef(function, span) => Some((function.name.as_str(), *span)),
                _ => None,
            });
            list("functions of an `impl`", names, found);
        }
        Node::Let { name, span, .. }
        | Node::For {
            var: name, span, ..
        }
        | Node::ForEach {
            var: name, span, ..
        } => keyword(name, *span, found),
        Node::LetTuple { names, span, .. } => {
            names.iter().for_each(|name| keyword(name, *span, found));
        }
        _ => {}
    }
}

fn list<'a>(what: &str, names: impl Iterator<Item = (&'a str, Span)>, found: &mut Vec<Refusal>) {
    let mut seen = BTreeSet::new();
    for (name, span) in names {
        if name != "_" && !seen.insert(name) {
            let message =
                format!("two {what} have the name `{name}`; give one of them another name");
            found.push((span, TWICE, message));
        }
    }
}
