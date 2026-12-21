// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The map `{ k: v }` and the set `{ a, b }` literals.
//!
//! A brace of one element without a comma is a block (`src/parser/block_expr.rs`), so a set of
//! one element keeps its comma: `{ a, }`. Printing `{a}` would turn the set into a block.

use super::{Printer, emit_expr};
use crate::ast::Node;

/// Print `{k: v, ...}`.
pub(super) fn emit_map(p: &mut Printer, entries: &[(Node, Node)]) {
    p.push("{");
    for (i, (k, v)) in entries.iter().enumerate() {
        if i > 0 {
            p.push(", ");
        }
        emit_expr(p, k);
        p.push(": ");
        emit_expr(p, v);
    }
    p.push("}");
}

/// Print `{a, b}`, and `{a,}` for one element.
pub(super) fn emit_set(p: &mut Printer, elements: &[Node]) {
    p.push("{");
    for (i, e) in elements.iter().enumerate() {
        if i > 0 {
            p.push(", ");
        }
        emit_expr(p, e);
    }
    if elements.len() == 1 {
        p.push(",");
    }
    p.push("}");
}
