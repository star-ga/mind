// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The kinds of a value that runs as the address of its parts, and the words for them.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::StructFieldTypes;
use super::types;
use crate::ast::TypeAnn;

/// What a value that runs as an address is.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Kind {
    Text,
    Record,
    Tuple,
    List,
    Map,
    Set,
    Bytes,
    Sum,
    Variant,
}

/// The kind of a value of the type `ty`, also behind a borrow; `None` for a number and for a type
/// that is not known.
pub(super) fn kind_of(ty: &TypeAnn, fields: &StructFieldTypes) -> Option<Kind> {
    Some(match ty {
        TypeAnn::Ref { target, .. } => return kind_of(target, fields),
        TypeAnn::Array { .. } | TypeAnn::Slice { .. } => Kind::List,
        TypeAnn::Tuple { elements } if elements.len() > 1 => Kind::Tuple,
        TypeAnn::Generic { name, .. } => match name.as_str() {
            "array" | "Vec" => Kind::List,
            "map" | "Map" => Kind::Map,
            "set" => Kind::Set,
            "Option" | "Result" => Kind::Sum,
            _ => return None,
        },
        TypeAnn::Named(name) => match name.as_str() {
            "string" | "String" | "std.string.String" => Kind::Text,
            name if name == "bytes" || name.starts_with("bytes[") => Kind::Bytes,
            _ if fields.keys().any(|(owner, _)| owner == name) => Kind::Record,
            _ if types::is_handle(ty, false, fields) => Kind::Variant,
            _ => return None,
        },
        _ => return None,
    })
}

impl Kind {
    pub(super) fn name(self) -> &'static str {
        match self {
            Kind::Text => "a text",
            Kind::Record => "a record",
            Kind::Tuple => "a tuple",
            Kind::List => "a list",
            Kind::Map => "a map",
            Kind::Set => "a set",
            Kind::Bytes => "a byte string",
            Kind::Sum => "an `Option` or a `Result`",
            Kind::Variant => "an enum value with parts",
        }
    }

    /// How a program gets a number out of such a value.
    pub(super) fn number(self) -> &'static str {
        match self {
            Kind::Text => {
                "write the number without quotes, or read it with \
                 `big_to_i64(big_parse(s).value)` from std.bignum and std.bignum_text"
            }
            Kind::List | Kind::Bytes => "write one element, `v[0]`, or the length, `v.len()`",
            Kind::Map => "write one value, `m.get(k)`, or the length, `m.len()`",
            Kind::Set => "write the length, `s.len()`",
            Kind::Sum | Kind::Variant => "take the value out with a `match`",
            Kind::Record => "write one field, `p.x`",
            Kind::Tuple => "write one part, `t.0`",
        }
    }

    /// How a program writes a value of the type `ty` of this kind; `fixed`: the number is written.
    pub(super) fn value(self, ty: &str, fixed: bool) -> String {
        match self {
            // A list and a map under the names that std gives them.
            Kind::Record if ty == "std.vec.Vec" => {
                "write the name of a list, as in `let v: array<i64> = [1, 2];`".to_string()
            }
            Kind::Record if ty == "std.map.Map" => {
                "write the name of a map, as in `let m: map<i64, i64> = {1: 2};`".to_string()
            }
            Kind::Text if fixed => "write the text in quotes".to_string(),
            Kind::Record if fixed => format!("write `{ty} {{ .. }}`"),
            Kind::Text | Kind::Record => {
                format!("write `(..) as {ty}` where the number is the address of one")
            }
            Kind::Tuple => "write `(a, b)`".to_string(),
            Kind::List => "write `[x]` for a list of one number, `[]` for an empty one".to_string(),
            Kind::Bytes => "write `[1, 2]`".to_string(),
            Kind::Map | Kind::Set => "write `{}` for an empty one and store in it".to_string(),
            Kind::Sum if ty.starts_with("Result") => "write `Ok(x)` or `Err(e)`".to_string(),
            Kind::Sum => "write `Some(x)` or `None`".to_string(),
            Kind::Variant => "write one of its variants".to_string(),
        }
    }
}
