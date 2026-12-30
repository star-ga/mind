// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An `i64` that can be the word of a text, a list or a record: std gives a key or a value of a
//! collection as a word (`map_key_at`, `vec_get`), and release 0.10.8 built a program that hands
//! such a word back to a map. That program builds with a warning until release 0.11.

use super::super::types::Ty;
use crate::ast::{Node, TypeAnn};
use crate::diagnostics::judged;
use crate::type_checker::TYPE_ERR_CODE;

/// The words and the code for `text`, the refusal of the argument `arg` of the type `found`.
pub(super) fn judge(arg: &Node, found: &Ty, text: String) -> (String, &'static str) {
    judged(!can_be_a_word(arg, found), text, TYPE_ERR_CODE)
}

/// Whether `arg` is an `i64` that no line shows to be a number: a name, a read or what a function
/// gives. A calculation, a literal and a length are numbers.
fn can_be_a_word(arg: &Node, found: &Ty) -> bool {
    if !matches!(
        found,
        Ty::Is(TypeAnn::ScalarI64) | Ty::Free(TypeAnn::ScalarI64)
    ) {
        return false;
    }
    let is_length = |name: &str| name == "len" || name.ends_with("_len");
    match arg {
        Node::Paren(inner, _) => can_be_a_word(inner, found),
        Node::MethodCall { method, .. } => !is_length(method),
        Node::Call { callee, .. } => !is_length(callee),
        Node::Lit(..) | Node::Binary { .. } | Node::Neg { .. } | Node::Not { .. } => false,
        _ => true,
    }
}
