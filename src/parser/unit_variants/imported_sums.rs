// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bare `Ok`, `Err`, `Some` or `None` of a file that imports an enum of the program named
//! `Result` or `Option`.
//!
//! Where the file cannot see the built-in enum of that name (`qualified_enums::built_in_names`),
//! the bare name is the variant of the program: it gets the key that the parser writes for
//! `Result::Ok`, as a value, as a call and as a pattern, so every route reads one name.

use std::collections::{BTreeMap, BTreeSet};

use super::{P, walk};
use crate::ast::{Literal, MatchArm, Module, Node, Pattern, Span};

/// The key and the number of values of each such name.
type Meant = BTreeMap<&'static str, (String, usize)>;

/// Write the enum before each such name of `module`.
pub(super) fn write_enum(module: &mut Module, p: &P<'_>) {
    let found = p.enum_scope.plain_variants(&p.import_paths);
    if found.is_empty() {
        return;
    }
    let own = own_names(&mut module.items);
    let mut meant: Meant = found.into_iter().map(|(v, key, n)| (v, (key, n))).collect();
    meant.retain(|name, _| !own.contains(*name));
    // `lib.Ok(1)` is the function of `lib`: only its place still tells the module.
    let of_a_module: BTreeSet<(usize, usize)> = (module.spelling.call_qualifiers.iter())
        .map(|(span, _)| (span.start(), span.end()))
        .collect();
    let bare = |span: &Span| !of_a_module.contains(&(span.start(), span.end()));
    for item in &mut module.items {
        walk(item, &mut |node| match node {
            Node::Call { callee, args, span } if !args.is_empty() && bare(span) => {
                if let Some((key, _)) = meant.get(callee.as_str()) {
                    callee.clone_from(key);
                }
            }
            Node::Lit(Literal::Ident(name), span) if bare(span) => {
                if let Some((key, 0)) = meant.get(name.as_str()) {
                    name.clone_from(key);
                }
            }
            Node::Match { arms, .. } => arms.iter_mut().for_each(|arm| whole(arm, &meant)),
            _ => {}
        });
    }
}

/// The names that `items` declare or bind: such a name keeps its own meaning.
fn own_names(items: &mut [Node]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for item in items {
        walk(item, &mut |node| match node {
            Node::Let { name, .. }
            | Node::Const { name, .. }
            | Node::ExternConst { name, .. }
            | Node::StructDef { name, .. }
            | Node::EnumDef { name, .. }
            | Node::TypeAlias { name, .. } => _ = found.insert(name.clone()),
            Node::For { var, .. } | Node::ForEach { var, .. } => _ = found.insert(var.clone()),
            Node::LetTuple { names, .. } => found.extend(names.iter().cloned()),
            Node::FnDef(fd, _) => {
                found.insert(fd.name.clone());
                found.extend(fd.params.iter().map(|param| param.name.clone()));
            }
            Node::Closure(data, _) => {
                found.extend(data.params.iter().map(|param| param.name.clone()));
            }
            Node::ExternBlock { fns, .. } => {
                found.extend(fns.iter().map(|function| function.name.clone()));
            }
            _ => {}
        });
    }
    found
}

/// The pattern of a whole arm. A bare `None` there is the variant; a part of that name is refused
/// behind this step (`patterns`).
fn whole(arm: &mut MatchArm, meant: &Meant) {
    if let Pattern::Ident(name) = &arm.pattern {
        if let Some((key, 0)) = meant.get(name.as_str()).filter(|_| name == "None") {
            arm.pattern = Pattern::EnumVariant {
                path: key.clone(),
                args: Vec::new(),
            };
        }
    }
    parts(&mut arm.pattern, meant);
}

fn parts(pattern: &mut Pattern, meant: &Meant) {
    match pattern {
        Pattern::EnumVariant { path, args } => {
            if let Some((key, _)) = meant.get(path.as_str()) {
                path.clone_from(key);
            }
            args.iter_mut().for_each(|part| parts(part, meant));
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter_mut().for_each(|(_, part)| parts(part, meant));
        }
        Pattern::Tuple(list) => list.iter_mut().for_each(|part| parts(part, meant)),
        Pattern::Ident(_) | Pattern::Literal(_) | Pattern::Wildcard => {}
    }
}
