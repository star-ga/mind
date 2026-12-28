// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What a pattern and a loop give the names that they bind, as far as the file
//! says it. A number has no member, so a name of an import may stand for one.

use super::local_kinds::Init;
use crate::ast::{Literal, Node, TypeAnn};

/// The types of the values in the variant `path` of an enum in `items`.
pub(super) fn payload<'m>(items: &'m [Node], path: &str) -> &'m [TypeAnn] {
    let whole = |e: &str, v: &str| {
        let rest = path.strip_prefix(e);
        rest.is_some_and(|r| r.strip_prefix("::").or(r.strip_prefix('.')) == Some(v))
    };
    let found = items.iter().find_map(|item| match item {
        Node::EnumDef { name, variants, .. } => variants.iter().find(|v| whole(name, &v.name)),
        _ => None,
    });
    found.map_or(&[][..], |variant| variant.payload.as_slice())
}

/// The element of `collection`, the value or the type of an array.
pub(super) fn element(collection: Init<'_>) -> Init<'_> {
    match collection {
        Init::Type(TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. }) => {
            Init::Type(element)
        }
        Init::Type(TypeAnn::Generic { name, args }) if name == "array" => {
            args.first().map_or(Init::Unknown, Init::Type)
        }
        Init::Value(Node::ArrayLit { elements, .. }) => match elements.first() {
            Some(e @ (Node::Lit(Literal::Int(_), _) | Node::StructLit { .. })) => Init::Value(e),
            _ => Init::Unknown,
        },
        _ => Init::Unknown,
    }
}
