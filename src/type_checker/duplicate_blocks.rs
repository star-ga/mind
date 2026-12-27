// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One name in two `module { ... }` blocks of a file, or in a block and beside it.
//!
//! The blocks of a file share one namespace in this compiler, and its last enum, alias or function
//! of a name is the one that each block reads. So a block whose own declaration would give another
//! value is refused. Two declarations in one list are refused by the parser (`E2720`).

use super::{any, diag_from_span, owner_is, readers};
use crate::ast::{EnumVariant, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::Diagnostic;
use crate::eval::type_names::each_type;

/// A declaration, its name, its place and the items of its block.
type Declared<'a> = (&'a Node, &'a str, Span, &'a [Node]);

pub(super) fn check(items: &[Node], src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    if !items.iter().any(|item| matches!(item, Node::Block { .. })) {
        return;
    }
    let mut all = Vec::new();
    collect(items, &mut all);
    for (at, one) in all.iter().enumerate() {
        let (node, name, span, scope) = *one;
        let mut later = all[at + 1..].iter().rev();
        let Some(last) = later.find(|other| other.1 == name && other.3.as_ptr() != scope.as_ptr())
        else {
            continue;
        };
        let users = || readers(items, scope, name);
        let what = match (node, last.0) {
            (Node::FnDef(..), Node::FnDef(..)) => "function",
            (Node::TypeAlias { target: a, .. }, Node::TypeAlias { target: b, .. })
                if a != b && writes(users(), name) =>
            {
                "type alias"
            }
            (Node::EnumDef { variants: a, .. }, Node::EnumDef { variants: b, .. })
                if other_value(a, b, &users(), name) =>
            {
                "enum"
            }
            _ => continue,
        };
        let message = format!(
            "duplicate {what} declaration `{name}` in the transparent module namespace, where each \
             block reads the last one; rename one declaration"
        );
        let new = diag_from_span(src, file, message, span, "E2035");
        // A cast of the enum has its own report at the same place.
        if !errs
            .iter()
            .any(|e| e.code == new.code && e.span == new.span)
        {
            errs.push(new);
        }
    }
}

fn collect<'a>(items: &'a [Node], all: &mut Vec<Declared<'a>>) {
    for item in items {
        match item {
            Node::FnDef(function, span) => all.push((item, &function.name, *span, items)),
            Node::TypeAlias { name, span, .. } | Node::EnumDef { name, span, .. } => {
                all.push((item, name, *span, items));
            }
            Node::Block { stmts, .. } => collect(stmts, all),
            _ => {}
        }
    }
}

/// Does one of these declarations write `name` as a type?
fn writes(users: Vec<&Node>, name: &str) -> bool {
    let found = std::cell::Cell::new(false);
    let note = |ty: &TypeAnn| {
        crate::eval::type_aliases::each_name(ty.clone(), &|written| {
            found.set(found.get() || written == name);
            None
        })
    };
    let users = users.into_iter();
    users.for_each(|item| each_type(&mut item.clone(), &note));
    found.get()
}

/// Would the enum with the variants `last` give `users` another value than `own`? The
/// parts of a variant differ in a type, or in their order where the block gives them by place.
fn other_value(own: &[EnumVariant], last: &[EnumVariant], users: &[&Node], name: &str) -> bool {
    let of = |variant: &EnumVariant| last.iter().find(|v| v.name == variant.name);
    let parts = |variant: &EnumVariant| {
        let types = variant.field_names.iter().zip(&variant.payload);
        let mut types: Vec<_> = types
            .map(|(n, ty)| (n.clone(), format!("{ty:?}")))
            .collect();
        types.sort();
        types
    };
    let types = |a: &EnumVariant, b: &EnumVariant| match a.field_names.is_empty() {
        true => a.payload != b.payload,
        false => parts(a) != parts(b),
    };
    let other_types = own.iter().any(|v| of(v).is_none_or(|b| types(v, b)));
    let other_order = own
        .iter()
        .any(|v| of(v).is_none_or(|b| v.field_names != b.field_names));
    let names = |fields| any(users.to_vec(), &|node| names_variant(node, name, fields));
    (other_types && names(true)) || (other_order && names(false))
}

/// Does `node` make or test a variant of the enum `name`? With `fields` also by the names of its
/// fields, else only by the places of its parts.
fn names_variant(node: &Node, name: &str, fields: bool) -> bool {
    match node {
        Node::Call { callee, .. } => owner_is(callee, name),
        Node::StructLit { name: path, .. } => fields && owner_is(path, name),
        Node::Match { arms, .. } => arms.iter().any(|arm| match &arm.pattern {
            Pattern::EnumVariant { path, args } => !args.is_empty() && owner_is(path, name),
            Pattern::EnumStruct { path, .. } => fields && owner_is(path, name),
            _ => false,
        }),
        _ => false,
    }
}
