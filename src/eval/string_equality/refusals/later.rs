// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The forms that release 0.10 builds with a warning and that release 0.11 refuses.

use super::super::elements::unseen::with_way;
use super::{Refused, RefusedKind, message};

/// The one switch of the forms that release 0.10 builds and release 0.11 refuses: a value whose type
/// has another name than the declared one and that may be read rightly, and a type name that
/// nothing declares.
pub(crate) const LATER_IS_REFUSED: bool = false;

/// The switch of a record of another layout: `true` refuses it at each place, whatever is read of
/// it. Release 0.10 warns, and refuses it where a line that surely runs uses a field that it
/// misreads (`elements::certain`, `elements::handed`).
pub(crate) const LAYOUT_IS_REFUSED: bool = false;

/// What such a warning adds to the text of the refusal.
pub(crate) const LATER: &str = "; refused from 0.11 on";

impl Refused {
    /// Whether only release 0.11 refuses this.
    pub(super) fn is_later(&self) -> bool {
        matches!(self.kind, RefusedKind::TypeLater | RefusedKind::UnknownType)
    }
}

/// The message for `refused`, with the release that refuses it where this one only warns.
pub(crate) fn refusal_message(refused: &Refused) -> String {
    let text = with_way(message(refused));
    match refused.is_later() && refused.warns() {
        true => text + LATER,
        false => text,
    }
}

/// The text about the type name `name`, which nothing declares.
pub(super) fn unknown_type(name: &str) -> String {
    let parts = match name {
        "str" => return "unknown type `str`: the type of a text is `String`".to_string(),
        "array" | "set" | "Option" => "i64",
        "map" | "Result" => "i64, i64",
        _ => {
            return format!(
                "unknown type `{name}`: declare it (`struct {name} {{ .. }}`, `enum {name} {{ .. }}` \
                 or `type {name} = i64;`), or import the module that declares it"
            );
        }
    };
    format!("`{name}` is no type without its parts: write `{name}<{parts}>`")
}
