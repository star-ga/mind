// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The key of a map or a set: which types it can have, and the key that a function `map_..` of std
//! gets.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::lists::unparen;
use super::super::types::{Ty, is_float, is_handle};
use super::{Class, Stores};
use crate::ast::{Node, Span, TypeAnn};
use crate::diagnostics::VALUE_CHANGE_CODE;
use crate::doc::render_type;
use crate::eval::lower::map_methods::keyed;
use crate::eval::string_equality::LATER;
use crate::type_checker::TYPE_ERR_CODE;

/// The one switch of the keys that are a float, a record, a tuple or a list: `true` turns the warning
/// into the refusal of 0.11. Release 0.10 finds such a key by its 64 bits.
const KEY_IS_REFUSED: bool = false;

impl Stores<'_> {
    /// Report a map or a set of the type `of` whose keys are no numbers, no variants without a
    /// value and no texts: two equal records are two addresses, so a key would not be found. It is
    /// a warning ([`KEY_IS_REFUSED`]), but `true` where the key `sought` is a record that the
    /// source makes new there: no map has it.
    pub(in super::super) fn no_key(
        &mut self,
        of: &TypeAnn,
        at: Span,
        sought: Option<&Node>,
    ) -> bool {
        let Some((kind, parts)) = keyed(of) else {
            return false;
        };
        let key = &parts[0];
        let float = is_float(key);
        let why = if float {
            "two floats that print alike can differ, and `NaN` equals no key"
        } else if self.class(key) != Some(Class::Text) && is_handle(key, false, self.fields) {
            "two equal values are two addresses, so an equal key is not found"
        } else {
            return false;
        };
        let text = format!(
            "a {kind} has no keys of type `{}`: {why}; use a whole number or a text as the key",
            render_type(key)
        );
        let new = |node: &Node| {
            matches!(
                unparen(node),
                Node::StructLit { .. } | Node::Tuple { .. } | Node::ArrayLit { .. }
            )
        };
        let refused = KEY_IS_REFUSED || !float && sought.is_some_and(new);
        match refused {
            true => self.report(text, at, TYPE_ERR_CODE),
            false => self.report(text + LATER, at, VALUE_CHANGE_CODE),
        }
        refused
    }

    /// Refuse a float as the key `arg` of a map or a set with float keys: no release had a build of
    /// it. A whole number there is one, with the warning of [`Stores::no_key`].
    pub(in super::super) fn float_key(&mut self, place: &TypeAnn, arg: &Node, found: &Ty) {
        let float = match found {
            Ty::Float => true,
            Ty::Is(ty) | Ty::Free(ty) => is_float(ty),
            _ => false,
        };
        if float && is_float(place) {
            let text = format!(
                "no build finds a key of type `{}` that is a float: use a whole number or a text as \
                 the key",
                render_type(place)
            );
            self.report(text, arg.span(), TYPE_ERR_CODE);
        }
    }

    /// Check the key `arg` that the function `callee` of std gets for the collection `of`: the
    /// functions `map_..` find a key of a map with text keys by its bytes, as the methods do.
    pub(in super::super) fn named_key(
        &mut self,
        (callee, span): (&str, Span),
        of: Option<&Ty>,
        (arg, found): (&Node, &Ty),
    ) {
        let Some(Ty::Is(of)) = of else {
            return;
        };
        let Some((_, parts)) = keyed(of) else {
            return;
        };
        let names = ["map_get", "map_insert", "map_contains_key"];
        let named = names
            .iter()
            .any(|n| super::super::calls::std_fn("std.map", n, callee, span));
        let text = self.class(&parts[0]) == Some(Class::Text);
        let stored = super::super::calls::std_fn("std.map", "map_insert", callee, span);
        let sought = (!stored).then_some(arg);
        if named && !self.no_key(of, span, sought) && text && self.other_class(&parts[0], found) {
            let of = render_type(of);
            let text = format!("`{callee}` of a `{of}` takes a text as the key");
            self.report_word((arg, found), None, text);
        }
    }
}
