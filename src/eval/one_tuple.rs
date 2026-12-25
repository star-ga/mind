// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The compiled form of a tuple of one element: the element itself, with no record in memory.
//!
//! The integer pass (`int_types`) reads the types from `(e,)`, `let (a,) = t;` and the pattern
//! `(p,)`, then writes these forms, so nothing behind it loads through an element.

use std::borrow::Cow;

use crate::ast::Pattern;
#[cfg(feature = "std-surface")]
use crate::ast::{Node, TypeAnn};

/// `(e,)` as `(e)`.
#[cfg(feature = "std-surface")]
pub(super) fn value(node: &mut Node) -> bool {
    match node {
        Node::Tuple { elements, span } if elements.len() == 1 => {
            let (element, span) = (elements.remove(0), *span);
            *node = Node::Paren(Box::new(element), span);
            true
        }
        _ => false,
    }
}

/// `let (a,) = t;` as `let a = t;`, with the type of the element when it is known.
#[cfg(feature = "std-surface")]
pub(super) fn binding(node: &mut Node, ty: Option<TypeAnn>) -> bool {
    let Node::LetTuple {
        names,
        mutable,
        value,
        span,
    } = node
    else {
        return false;
    };
    if names.len() != 1 {
        return false;
    }
    let unit = Node::Tuple {
        elements: Vec::new(),
        span: *span,
    };
    *node = Node::Let {
        name: names.remove(0),
        mutable: *mutable,
        ann: ty,
        value: std::mem::replace(value, Box::new(unit)),
        span: *span,
    };
    true
}

/// `pattern` with `p` in the place of each `(p,)`.
pub(super) fn pattern(pattern: &Pattern) -> Cow<'_, Pattern> {
    if !has_one(pattern) {
        return Cow::Borrowed(pattern);
    }
    let all = |parts: &[Pattern]| -> Vec<Pattern> {
        let parts = parts.iter();
        parts.map(|part| self::pattern(part).into_owned()).collect()
    };
    Cow::Owned(match pattern {
        Pattern::Tuple(parts) if parts.len() == 1 => self::pattern(&parts[0]).into_owned(),
        Pattern::Tuple(parts) => Pattern::Tuple(all(parts)),
        Pattern::EnumVariant { path, args } => Pattern::EnumVariant {
            path: path.clone(),
            args: all(args),
        },
        Pattern::EnumStruct { path, fields } => {
            let fields = fields.iter();
            let part =
                |(name, part): &(String, Pattern)| (name.clone(), self::pattern(part).into_owned());
            Pattern::EnumStruct {
                path: path.clone(),
                fields: fields.map(part).collect(),
            }
        }
        other => other.clone(),
    })
}

/// Put the compiled form of `pattern` in its place.
#[cfg(feature = "std-surface")]
pub(super) fn flatten(pattern: &mut Pattern) -> bool {
    let flat = match self::pattern(pattern) {
        Cow::Owned(flat) => flat,
        Cow::Borrowed(_) => return false,
    };
    *pattern = flat;
    true
}

pub(super) fn has_one(pattern: &Pattern) -> bool {
    match pattern {
        Pattern::Tuple(parts) => parts.len() == 1 || parts.iter().any(has_one),
        Pattern::EnumVariant { args, .. } => args.iter().any(has_one),
        Pattern::EnumStruct { fields, .. } => fields.iter().any(|(_, part)| has_one(part)),
        Pattern::Literal(_) | Pattern::Ident(_) | Pattern::Wildcard => false,
    }
}
