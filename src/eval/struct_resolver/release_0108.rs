// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What release 0.10.8 knew of the elements of a list. A program in which a record stands at the
//! place of one with another layout gets a warning. Release 0.10.8 refused such a program where it
//! did not know the record of an element, and a read that is new since then can give the word of
//! another field. So the lowering of such a program knows no more than release 0.10.8 did, and
//! refuses the same reads.

use std::cell::Cell;

use crate::ast::{Node, TypeAnn};
use crate::eval::int_types::unwritten;

thread_local! {
    /// Has the program of the module that is lowered next such a record?
    static NOTED: Cell<bool> = const { Cell::new(false) };
    static ON: Cell<bool> = const { Cell::new(false) };
}

/// Note what the check of the module that is lowered next found.
pub(crate) fn note(apart: bool) {
    NOTED.set(apart);
}

/// Does the lowering know only what release 0.10.8 knew?
pub(crate) fn is_on() -> bool {
    ON.get()
}

/// Can a value of the type `ty` hold no record? No new knowledge of such an element is a danger.
pub(crate) fn is_plain(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32 | TypeAnn::ScalarI64 | TypeAnn::ScalarU32 => true,
        TypeAnn::ScalarF32 | TypeAnn::ScalarF64 | TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => {
            matches!(
                name.as_str(),
                "i8" | "u8" | "i16" | "u16" | "i32" | "u32" | "i64" | "u64" | "isize" | "usize"
            ) || matches!(
                name.as_str(),
                "bool" | "f32" | "f64" | "string" | "String" | "bytes"
            )
        }
        TypeAnn::Generic { args, .. } => args.iter().all(is_plain),
        TypeAnn::Tuple { elements } => elements.iter().all(is_plain),
        TypeAnn::Ref { target: of, .. }
        | TypeAnn::Slice { element: of, .. }
        | TypeAnn::Array { element: of, .. } => is_plain(of),
        _ => false,
    }
}

/// What release 0.10.8 had in the place of the collection `node`: it wrote no type around the map in
/// `h.m.get(k)` or around that call. `None` where the source writes the type.
pub(crate) fn seen(node: &Node) -> Option<&Node> {
    match node {
        Node::As { ty, .. } if is_on() && !is_plain(ty) => {
            Some(unwritten(node)).filter(|inner| !matches!(inner, Node::As { .. }))
        }
        _ => Some(node),
    }
}

/// Is `node` a collection that a map gives, of which release 0.10.8 did not know that it is one?
pub(crate) fn is_unseen(node: &Node) -> bool {
    let call = matches!(seen(node), Some(Node::MethodCall { .. }));
    call && matches!(node, Node::As { .. })
}

/// Holds the switch for the lowering of one module.
pub(crate) struct Guard(bool);

/// Take over what [`note`] says until the guard is dropped.
pub(crate) fn enter() -> Guard {
    Guard(ON.replace(NOTED.take()))
}

impl Drop for Guard {
    fn drop(&mut self) {
        ON.set(self.0);
    }
}
