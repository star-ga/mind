// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The table against the text of std.

use super::super::roots::changed_parameters;
use super::*;
use crate::ast::{Node, TypeAnn};
use std::collections::BTreeSet;

/// Each public function of std that changes the record of its first argument through another one of
/// the table, or through the words of the record, and gives that record back, stands in it. So does
/// no other name.
#[test]
fn the_table_has_each_function_of_std_that_gives_its_changed_argument_back() {
    let std = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("std");
    let (mut found, mut known) = (BTreeSet::new(), BTreeSet::new());
    for entry in std::fs::read_dir(std).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|end| end != "mind") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let Ok(module) = crate::parser::parse(&text) else {
            continue;
        };
        let changed = changed_parameters(&module);
        for item in &module.items {
            let Node::FnDef(fd, span) = item else {
                continue;
            };
            let record = |ty: &TypeAnn| match ty {
                TypeAnn::Named(name) => Some(name.clone()),
                _ => None,
            };
            let first = fd.params.first();
            let of = first.and_then(|param| record(&param.ty));
            let same = of.is_some() && fd.ret_type.as_ref().and_then(record) == of;
            if !fd.is_pub || !same {
                continue;
            }
            known.insert(fd.name.clone());
            let name = &first.unwrap().name;
            let body = &text[span.start()..span.end()];
            let words = body.contains(&format!("__mind_store_i64({name},"));
            let grown = body.contains("vec_push(") || body.contains("__mind_realloc(");
            if changed.get(&fd.name) == Some(&0) || words || grown {
                found.insert(fd.name.clone());
            }
        }
    }
    let table: BTreeSet<String> = CHANGES.iter().map(|name| name.to_string()).collect();
    assert_eq!(table.difference(&known).count(), 0, "{table:?}\n{known:?}");
    let missing: Vec<_> = found.difference(&table).collect();
    assert!(missing.is_empty(), "{missing:?}");
    for name in ["string_push_capacity", "string_slice_from", "tui_box_row"] {
        assert!(!changes_first(name), "{name}");
    }
}
