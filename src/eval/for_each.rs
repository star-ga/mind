// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `for k in m`: a round reads a key of a map or a set, in the order of insertion, or a byte of a
//! string. The integer pass writes the type on the collection (`Typer::name_collection`).

use super::{
    ARRAY_VEC_SENTINEL, HashMap, LoweringContext, ScopeMap,
    field_access::{is_text, receiver_is_string, string_type_name, text_word},
    foreach_element_sentinel, receiver_collection_sentinel,
};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::slice_abi::is_vec_handle_sentinel;
use crate::ir::{BinOp, IRModule, Instr, ValueId};

/// The owner of the hidden name of a map or a set in its loop. No type has this name.
const KEYS: &str = "keys of a map";
/// The owner of the hidden name of the bytes of a string. A round reads inside of them, so its read
/// has no bounds check (`byte_index` has the one of a written index).
const BYTES: &str = "bytes of a string";
/// The owner of the hidden name of a fixed array. No type has this name.
const FIXED: &str = "values of a fixed array";
/// The read of a byte at an address.
const LOAD_BYTE: &str = "__mind_load_i8";

/// Why an element of a list that a map gives is not read (see `release_0108`).
pub(super) const UNSEEN: &str = "element of a list that a map gives, in a program with a record at \
                                 the place of one of another layout (see the warning)";

/// The function that reads the number of rounds, the owner of the hidden name that a round reads at
/// its index, and the owner of the loop variable.
pub(super) fn rounds(
    collection: &Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<Span, String>,
    context: &LoweringContext,
) -> (&'static str, &'static str, Option<String>) {
    if super::array_surface::fixed_length(collection, struct_env).is_some() {
        // A value of a written length: no call counts it, and a round reads it as `a[i]`.
        let element = foreach_element_sentinel(collection, ir, struct_env, receiver_types);
        return ("", FIXED, element);
    }
    if let Some(text) = text_keys(collection, ir, struct_env, receiver_types) {
        return ("map_len", KEYS, text.then(text_word));
    }
    // A `String` of the program is no string of std.
    if matches!(collection, Node::As { ty: TypeAnn::Named(name), .. } if name == "string")
        || context.std_string_visible
            && receiver_is_string(collection, ir, struct_env, receiver_types)
            && (is_text(collection, ir, struct_env, receiver_types)
                || (ir.struct_defs.get("String")).is_none_or(|own| *own == ["addr", "len", "cap"]))
    {
        // Its record has the length where the one of an array has it.
        return ("vec_len", BYTES, None);
    }
    let element = foreach_element_sentinel(collection, ir, struct_env, receiver_types);
    ("vec_len", ARRAY_VEC_SENTINEL, element)
}

/// The number of rounds: the written length of a fixed array, else what `len` reads.
pub(super) fn count(
    len: &str,
    collection: &Node,
    struct_env: &ScopeMap<String>,
    dst: ValueId,
    record: ValueId,
) -> Instr {
    match super::array_surface::fixed_length(collection, struct_env) {
        Some(length) => Instr::ConstI64(dst, length),
        None => Instr::legacy_call(dst, len.to_string(), vec![record]),
    }
}

/// The name of a fixed array that a round reads its element by: a store in the body makes a new
/// value of the array, which only this name has. A body that binds the name to another array is
/// refused, as `mindc test` refuses it. `None`: the round reads by the hidden name.
pub(super) fn live(
    (var, collection, body): (&str, &Node, &[Node]),
    owner: &str,
    span: Span,
    context: &mut LoweringContext,
) -> Option<String> {
    let Node::Lit(Literal::Ident(name), _) = collection else {
        return None;
    };
    if owner != FIXED || name == var {
        return None;
    }
    if body
        .iter()
        .any(|stmt| crate::eval::loops::rebinds(stmt, name))
    {
        context.refusal.get_or_insert(
            crate::eval::materialization::MaterializationRefusal::UnsupportedLoweringOperation {
                operation: "loop over a fixed array that its body assigns as a whole (assign the \
                            elements, or loop over a copy)",
                start: span.start(),
                end: span.end(),
            },
        );
    }
    Some(name.clone())
}

/// What the hidden name holds: the address of the bytes of a string, or the `record` itself.
pub(super) fn base(owner: &str, ir: &mut IRModule, record: ValueId) -> ValueId {
    if owner != BYTES {
        return record;
    }
    let bytes = ir.fresh();
    let load = "__mind_load_i64".to_string();
    ir.instrs
        .push(Instr::legacy_call(bytes, load, vec![record]));
    bytes
}

/// The function that reads `receiver[i]`, for that hidden name and for a record of `std.vec`.
pub(super) fn element_read(
    receiver: &Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<&'static str> {
    if let Node::Lit(Literal::Ident(name), _) = receiver {
        match struct_env.get(name).map(String::as_str) {
            Some(KEYS) => return Some("map_key_at"),
            Some(BYTES) => return Some(LOAD_BYTE),
            _ => {}
        }
    }
    let owner = receiver_collection_sentinel(receiver, ir, struct_env, receiver_types)?;
    is_vec_handle_sentinel(owner).then_some("vec_get")
}

/// The arguments of that function: a record and an index, or the address of a byte.
pub(super) fn read_args(
    read: &str,
    ir: &mut IRModule,
    base: ValueId,
    index: ValueId,
) -> Vec<ValueId> {
    if read != LOAD_BYTE {
        return vec![base, index];
    }
    let dst = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst,
        op: BinOp::Add,
        lhs: base,
        rhs: index,
    });
    vec![dst]
}

/// Are the keys of a map or a set strings? `None` for another collection.
fn text_keys(
    collection: &Node,
    ir: &IRModule,
    struct_env: &ScopeMap<String>,
    receiver_types: &HashMap<Span, String>,
) -> Option<bool> {
    // A key that the string analysis marked is a string.
    let is_text = |key: &Node| {
        crate::eval::string_equality::text_key(key).is_some()
            || receiver_is_string(key, ir, struct_env, receiver_types)
    };
    match collection {
        Node::Paren(inner, _) | Node::Ref { inner, .. } => {
            text_keys(inner, ir, struct_env, receiver_types)
        }
        Node::As {
            ty: TypeAnn::Generic { name, args },
            ..
        } if name == "map" || name == "set" => {
            Some(args.first().and_then(string_type_name).is_some())
        }
        Node::MapLit { entries, .. } => Some(entries.first().is_some_and(|(key, _)| is_text(key))),
        Node::SetLit { elements, .. } => Some(elements.first().is_some_and(is_text)),
        _ => None,
    }
}
