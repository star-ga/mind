// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The built-in `Result`, `Option` and `bytes` of lowering, and the types of the program that
//! have one of these names.
//!
//! An enum of the program replaces the built-in one of its name as a whole: its tags, its
//! boxed mark, its slot count and its payload types.

use super::register_enum_metadata;
use crate::ast::{self, Literal, Node, Pattern, TypeAnn};
use crate::eval::closures::node_children_ref;
use crate::ir::IRModule;

/// The declarations of `Result` and `Option` in `items` and in their `module` blocks.
type OwnSums<'a> = Vec<(&'a str, &'a [ast::EnumVariant])>;

fn own_sums<'a>(items: &'a [Node], found: &mut OwnSums<'a>) {
    for item in items {
        match item {
            Node::EnumDef { name, variants, .. } if name == "Result" || name == "Option" => {
                found.push((name, variants));
            }
            Node::Block { stmts, .. } => own_sums(stmts, found),
            _ => {}
        }
    }
}

thread_local! {
    /// Does the module that is lowered declare a struct `bytes`? Set at the start of each module.
    static OWN_BYTES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn register_own_bytes(items: &[Node]) {
    OWN_BYTES.set(declares_struct(items, "bytes"));
}

/// Is the type name `bytes` a struct of the program here, and not the byte string?
pub(super) fn own_bytes() -> bool {
    OWN_BYTES.get()
}

/// Does `items`, or one of its `module` blocks, declare a struct `name`?
fn declares_struct(items: &[Node], name: &str) -> bool {
    items.iter().any(|item| match item {
        Node::StructDef { name: own, .. } => own == name,
        Node::Block { stmts, .. } => declares_struct(stmts, name),
        _ => false,
    })
}

/// Does an enum of the program replace the built-in `family`? Not when the program also
/// writes a built-in variant that its own enum does not have: it uses both.
fn replaces(items: &[Node], own: &OwnSums<'_>, family: &str, built_in: [&str; 2]) -> bool {
    let mut declared = own.iter().filter(|(name, _)| *name == family).peekable();
    let mut all = own.iter().filter(|(name, _)| *name == family);
    let boxed = all.any(|(_, variants)| variants.iter().any(|v| !v.payload.is_empty()));
    crate::eval::result_variants::set_own_boxed(family, boxed);
    if declared.peek().is_none() {
        return false;
    }
    let variants: Vec<&str> = declared
        .flat_map(|(_, variants)| variants.iter().map(|v| v.name.as_str()))
        .collect();
    let missing: Vec<&str> = built_in
        .into_iter()
        .filter(|name| !variants.contains(name))
        .collect();
    let wanted = |spelled: &str| {
        let bare = spelled
            .strip_prefix(family)
            .and_then(|rest| rest.strip_prefix("::"));
        missing.contains(&bare.unwrap_or(spelled))
    };
    missing.is_empty() || !writes(items, &wanted)
}

/// Does `items` write a name that `wanted` takes, as a value, a callee, a pattern or a `?`?
fn writes(items: &[Node], wanted: &dyn Fn(&str) -> bool) -> bool {
    let mut pending: Vec<&Node> = items.iter().collect();
    while let Some(node) = pending.pop() {
        let found = match node {
            Node::Call { callee, .. } => wanted(callee),
            Node::Lit(Literal::Ident(name), _) => wanted(name),
            Node::Match { arms, .. } => arms.iter().any(|arm| pattern_writes(&arm.pattern, wanted)),
            Node::Try { .. } => true,
            _ => false,
        };
        if found {
            return true;
        }
        match node {
            Node::FnDef(function, _) => pending.extend(&function.body),
            Node::Closure(closure, _) => pending.extend(&closure.body),
            Node::ImplBlock { methods, .. } => pending.extend(methods),
            _ => pending.extend(node_children_ref(node)),
        }
    }
    false
}

fn pattern_writes(pattern: &Pattern, wanted: &dyn Fn(&str) -> bool) -> bool {
    let any = |parts: &[Pattern]| parts.iter().any(|part| pattern_writes(part, wanted));
    match pattern {
        Pattern::EnumVariant { path, args } => wanted(path) || any(args),
        Pattern::EnumStruct { path, fields } => {
            wanted(path) || fields.iter().any(|(_, p)| pattern_writes(p, wanted))
        }
        Pattern::Ident(name) => wanted(name),
        Pattern::Tuple(parts) => any(parts),
        Pattern::Literal(_) | Pattern::Wildcard => false,
    }
}

/// Install the tags, the boxed marks and the payload types of the built-in sums that no
/// enum of the program replaces.
pub(super) fn install_built_in(ir: &mut IRModule, items: &[Node]) {
    let mut own = OwnSums::new();
    own_sums(items, &mut own);
    let built_ins = [
        ("Result", [("Ok", true), ("Err", true)]),
        ("Option", [("Some", true), ("None", false)]),
    ];
    for (family, variants) in built_ins {
        if replaces(items, &own, family, variants.map(|(name, _)| name)) {
            continue;
        }
        ir.boxed_enums.insert(family.to_string());
        ir.enum_payload_slots.insert(family.to_string(), 2);
        for (tag, (variant, payload)) in variants.into_iter().enumerate() {
            let key = format!("{family}::{variant}");
            if payload {
                let types = vec![TypeAnn::ScalarI64];
                ir.enum_payload_types.insert(key.clone(), types);
            }
            ir.enum_variant_tags.insert(key, tag as i64);
        }
    }
}

/// Register the program's own `Result` / `Option` for the whole module, also above its
/// declaration, where the built-in one stood before.
pub(super) fn register_own(ir: &mut IRModule, items: &[Node]) {
    let mut own = OwnSums::new();
    own_sums(items, &mut own);
    for (name, variants) in own {
        register_enum_metadata(ir, name, variants);
    }
}
