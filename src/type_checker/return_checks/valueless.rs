// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! E2001 for a form that has no right value: a form of unit where a value is needed
//! (`unit_values`), and a record literal that does not name each field one time. The literal of
//! a variant has the same rule in the parser.
//!
//! A record is stored as the fields that its literal names, side by side. A literal without
//! one of them moved the fields behind it, a read of the missing one gave 0 or what stood
//! there, and a write of it went past the end of the record.

use std::collections::{BTreeMap, BTreeSet};

use super::super::nerve_walk::walk;
use super::super::{Pretty, TYPE_ERR_CODE, diag_from_span};
use crate::ast::{Module, Node, Span, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;

/// The end of each message on a literal of this file.
const RULE: &str = "a literal names every field one time";

/// The field names of each declaration of one struct name.
type Declared = BTreeMap<String, Vec<Vec<String>>>;

/// Is `message` a report of the rule on literals?
#[cfg(feature = "cross-module-imports")]
pub(super) fn is_literal(message: &str) -> bool {
    message.contains(RULE)
}

pub(in crate::type_checker) fn check(
    module: &Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let mut structs = Declared::new();
    let mut enums = BTreeSet::new();
    let mut literals: Vec<(&str, Vec<&str>, Span)> = Vec::new();
    for item in &module.items {
        walk(item, &mut |node| match node {
            Node::StructDef { name, fields, .. } => {
                let fields = fields.iter().map(|f| f.name.clone()).collect();
                structs.entry(name.clone()).or_default().push(fields);
            }
            Node::EnumDef { name, .. } => {
                enums.insert(name.as_str());
            }
            Node::StructLit { name, fields, span } => {
                let named = fields.iter().map(|f| f.name.as_str()).collect();
                literals.push((name.as_str(), named, *span));
            }
            _ => {}
        });
    }
    let aliases = LocalTypeAliases::new(&module.items);
    for (written, named, span) in literals {
        let resolved = match aliases.resolve(&TypeAnn::Named(written.to_string())) {
            TypeAnn::Named(name) => name,
            _ => continue,
        };
        // `E.V { .. }` and `E::V { .. }` build a variant, not a struct.
        let variant = |(owner, _): (&str, &str)| {
            let owner = owner.rsplit('.').next().unwrap_or(owner);
            enums.contains(owner)
                || crate::ir::with_global_enums(|g| g.names.iter().any(|n| n == owner))
        };
        if resolved.contains("::") || resolved.rsplit_once('.').is_some_and(variant) {
            continue;
        }
        for text in wrong(written, &named, &candidates(&structs, &resolved)) {
            errs.push(diag_from_span(src, file, text, span, TYPE_ERR_CODE));
        }
    }
}

/// What the literal `written`, which names `named`, does against the rule. Nothing when no
/// declaration is known, and nothing when one that the name can mean fits.
fn wrong(written: &str, named: &[&str], declared: &[Vec<String>]) -> Vec<String> {
    let mut found = Vec::new();
    let mut once = BTreeSet::new();
    // A field that is named twice: one value was stored, the other expression never ran.
    for field in named {
        if !once.insert(*field) {
            found.push(format!(
                "type mismatch: the literal `{written}` names the field `{field}` twice; {RULE}"
            ));
        }
    }
    // A field that no declaration of the name has was dropped without a word.
    for field in &once {
        if !declared.is_empty() && !declared.iter().any(|d| d.iter().any(|x| x == field)) {
            found.push(format!(
                "type mismatch: the struct `{written}` has no field `{field}`; {RULE}"
            ));
        }
    }
    let absent = |fields: &Vec<String>| {
        let absent = fields.iter().filter(|f| !once.contains(f.as_str()));
        absent.cloned().collect::<Vec<_>>()
    };
    if declared.iter().any(|fields| absent(fields).is_empty()) {
        return found;
    }
    if let Some(first) = declared.first() {
        let absent = absent(first);
        let list = |form: fn(&String) -> String| {
            let each = absent.iter().map(form);
            each.collect::<Vec<_>>().join(", ")
        };
        found.push(format!(
            "type mismatch: the literal `{written}` has no value for field {}; {RULE}: write \
             {} in it",
            list(|f| format!("`{f}`")),
            list(|f| format!("`{f}: <value>`")),
        ));
    }
    found
}

/// The declarations that `name` can mean: the one of its module where the path names one, the
/// own ones of the file for a bare name, else those of the project.
fn candidates(local: &Declared, name: &str) -> Vec<Vec<String>> {
    if name.contains('.') {
        let of_module = of_module(name);
        if !of_module.is_empty() {
            return of_module;
        }
    }
    let tail = name.rsplit_once('.').map_or(name, |(_, tail)| tail);
    let mut found: Vec<Vec<String>> = local.get(tail).into_iter().flatten().cloned().collect();
    if tail == name && !found.is_empty() {
        return found;
    }
    crate::ir::with_global_enums(|g| {
        let dotted = format!(".{tail}");
        let qualified = g.qualified_structs.iter();
        let qualified = qualified.filter(|(key, _)| *key == name || key.ends_with(&dotted));
        let bare = g.structs.get_key_value(tail);
        for (_, (names, _)) in qualified.chain(bare) {
            found.push(names.clone());
        }
    });
    found
}

/// The declarations of the project that the path `name` (`module.Name`) names.
fn of_module(name: &str) -> Vec<Vec<String>> {
    crate::ir::with_global_enums(|g| {
        let dotted = format!(".{name}");
        let qualified = g.qualified_structs.iter();
        let named = qualified.filter(|(key, _)| *key == name || key.ends_with(&dotted));
        named.map(|(_, (names, _))| names.clone()).collect()
    })
}
