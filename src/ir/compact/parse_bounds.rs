// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Bounds of the mic@1 text loader on untrusted input: the node id and the
//! bracketed list arguments. Each returns an error message, never a panic.

use super::emit::binop_str;
use super::parse::MAX_NODE_COUNT;
use crate::ir::BinOp;
use crate::types::intern::try_intern_str;

/// The longest symbolic dimension name. The interner keeps each name for the life
/// of the process, so a server that reads many modules keeps all of them.
const MAX_DIM_NAME_BYTES: usize = 256;

/// The interned dimension name, or why there is none.
pub(super) fn dim_name(name: &str) -> Result<&'static str, String> {
    if name.len() > MAX_DIM_NAME_BYTES {
        return Err(format!(
            "dimension name of {} bytes exceeds the limit {MAX_DIM_NAME_BYTES}",
            name.len()
        ));
    }
    try_intern_str(name).ok_or_else(|| {
        format!(
            "string interner capacity exceeded for symbol '{name}' - too many unique symbolic dimensions"
        )
    })
}

/// The largest node id a mic@1 module may name: 1,024 ids for each node a
/// module may hold, so a sparse id from a real emitter fits and an id cannot
/// size the dense tables of a later canonicalization past this bound.
const MAX_NODE_ID: usize = MAX_NODE_COUNT * 1024;

/// The `next_id` that covers node `id`, or an error past [`MAX_NODE_ID`].
pub(super) fn next_id_after(id: usize) -> Result<usize, String> {
    if id >= MAX_NODE_ID {
        return Err(format!(
            "node id {id} exceeds the limit {MAX_NODE_ID} of a mic@1 module"
        ));
    }
    Ok(id + 1)
}

/// The text between `prefix` (which ends in `[`) and the closing `]` of `arg`.
pub(super) fn list_body<'a>(arg: &'a str, prefix: &str) -> Result<&'a str, String> {
    arg.strip_prefix(prefix)
        .and_then(|rest| rest.strip_suffix(']'))
        .ok_or_else(|| format!("malformed list argument `{arg}`: want {prefix}...]"))
}

/// The operator with the name `kind`: the reader takes each name that [`binop_str`] writes.
pub(super) fn binop_of(kind: &str) -> Option<BinOp> {
    let ops = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::Div,
        BinOp::Mod,
        BinOp::Lt,
        BinOp::Le,
        BinOp::Gt,
        BinOp::Ge,
        BinOp::Eq,
        BinOp::Ne,
        #[cfg(feature = "std-surface")]
        BinOp::BitAnd,
        #[cfg(feature = "std-surface")]
        BinOp::BitOr,
        #[cfg(feature = "std-surface")]
        BinOp::BitXor,
        #[cfg(feature = "std-surface")]
        BinOp::Shl,
        #[cfg(feature = "std-surface")]
        BinOp::Shr,
    ];
    ops.into_iter().find(|op| binop_str(*op) == kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_body_needs_both_brackets() {
        assert_eq!(list_body("s=[1,2]", "s=["), Ok("1,2"));
        assert_eq!(list_body("s=[]", "s=["), Ok(""));
        assert!(list_body("s=[", "s=[").is_err());
        assert!(list_body("s=[1,2", "s=[").is_err());
    }

    #[test]
    fn node_id_is_bounded() {
        assert_eq!(next_id_after(0), Ok(1));
        assert!(next_id_after(MAX_NODE_ID).is_err());
        assert!(next_id_after(usize::MAX).is_err());
    }
}
