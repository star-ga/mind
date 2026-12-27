// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The methods of `map<K, V>` and `set<T>`: what each one takes, what it gives, and which function
//! of the runtime runs (`runtime-support/mind_map.mind`). The type check, the pass that writes
//! types and the lowering read this one table.

use crate::ast::TypeAnn;

/// What an argument is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Part {
    /// A key of a map, or an element of a set.
    Key,
    Value,
    /// A set of the same type.
    Set,
}

/// What a method gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gives {
    /// A collection of the type of the receiver.
    Same,
    Value,
    /// A list of the keys, or of the values, in the order of the map.
    Keys,
    Values,
    /// A count, or 1 and 0 for yes and no.
    Number,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Method {
    pub(crate) takes: &'static [Part],
    pub(crate) gives: Gives,
    function: &'static str,
    /// A `function` with `_str` is the one for text keys.
    by_key: bool,
    /// The language had no such method up to 0.10.8: a function `map_<name>` or `set_<name>` of
    /// the program with that many parameters is still what the call means.
    pub(crate) added: bool,
}

impl Method {
    /// The function of the runtime, for keys that are a `text` or not.
    pub(crate) fn function(&self, text: bool) -> String {
        let end = if text && self.by_key { "_str" } else { "" };
        format!("{}{end}", self.function)
    }
}

/// The method `name` of a `kind` (`map` or `set`).
pub(crate) fn method(kind: &str, name: &str) -> Option<Method> {
    use Part::{Key, Set, Value};
    let made = |takes, gives, function, by_key, added| Method {
        takes,
        gives,
        function,
        by_key,
        added,
    };
    Some(match (kind, name) {
        ("map", "insert") => made(&[Key, Value], Gives::Same, "map_insert", true, false),
        ("map", "get") => made(&[Key], Gives::Value, "map_get", true, false),
        ("map", "contains_key") | ("set", "contains" | "has") => {
            made(&[Key], Gives::Number, "map_contains_key", true, false)
        }
        ("set", "add" | "insert") => made(&[Key], Gives::Same, "map_insert", true, false),
        ("map" | "set", "len" | "length") => made(&[], Gives::Number, "map_len", false, false),
        ("map", "get_or") => made(&[Key, Value], Gives::Value, "map_get_or", true, true),
        ("map" | "set", "remove") => made(&[Key], Gives::Same, "map_remove", true, true),
        ("map" | "set", "is_empty") => made(&[], Gives::Number, "map_is_empty", false, true),
        ("map" | "set", "clear") => made(&[], Gives::Same, "map_clear", false, true),
        ("map", "keys") => made(&[], Gives::Keys, "map_keys", false, false),
        ("map", "values") => made(&[], Gives::Values, "map_values", false, true),
        ("set", "union") => made(&[Set], Gives::Same, "set_union", true, true),
        ("set", "intersection") => made(&[Set], Gives::Same, "set_intersection", true, true),
        ("set", "difference") => made(&[Set], Gives::Same, "set_difference", true, true),
        _ => return None,
    })
}

/// The name and the parts of a map or a set, also behind a borrow.
pub(crate) fn keyed(of: &TypeAnn) -> Option<(&str, &[TypeAnn])> {
    match of {
        TypeAnn::Ref { target, .. } => keyed(target),
        TypeAnn::Generic { name, args }
            if name == "map" && args.len() == 2 || name == "set" && args.len() == 1 =>
        {
            Some((name, args))
        }
        _ => None,
    }
}

/// The names of the functions of the program that a call of the added method `name` of a `kind`
/// means before the one of the language ([`takes_map`]).
pub(crate) fn own_names(kind: &str, name: &str) -> Vec<String> {
    match kind {
        "set" => vec![format!("set_{name}"), format!("map_{name}")],
        _ => vec![format!("map_{name}")],
    }
}

/// Do the parameters of a function of the program make it a method of a map or a set?
pub(crate) fn takes_map(params: &[TypeAnn]) -> bool {
    let mut first = params.first();
    while let Some(TypeAnn::Ref { target, .. }) = first {
        first = Some(target);
    }
    let name = match first {
        Some(TypeAnn::Named(name) | TypeAnn::Generic { name, .. }) => name,
        _ => return false,
    };
    matches!(name.rsplit('.').next(), Some("map" | "set" | "Map"))
}

/// Does `receiver.name(..)` with `given` arguments on a `kind` mean a function of the program?
#[cfg(feature = "std-surface")]
pub(in crate::eval) fn is_own(kind: &str, name: &str, given: usize) -> bool {
    use crate::eval::callees::{program_has, signature_of};

    let own = |name: &String| match signature_of(name) {
        Some(found)
            if found
                .owner
                .as_ref()
                .is_some_and(|of| of.starts_with("std.")) =>
        {
            false
        }
        Some(found) => found.params.len() == given + 1 && takes_map(&found.params),
        None => program_has(name, given + 1),
    };
    own_names(kind, name).iter().any(own)
}

/// Is `function` the one that an added method would have as a function of the program? Such a
/// call means the program, although the runtime has a function of the same name.
pub(crate) fn is_added(function: &str) -> bool {
    let name = function.strip_suffix("_str").unwrap_or(function);
    let found = name.split_once('_');
    found.is_some_and(|(kind, name)| method(kind, name).is_some_and(|m| m.added))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_method_names_a_function_of_the_runtime() {
        let runtime = crate::test::std_import_fns::std_link_set::runtime_support_exports();
        let names = "insert get contains_key contains has add len length get_or remove is_empty \
                     clear keys values union intersection difference";
        let mut seen = 0;
        for kind in ["map", "set"] {
            for found in names
                .split_whitespace()
                .filter_map(|name| method(kind, name))
            {
                for text in [false, true] {
                    let function = found.function(text);
                    assert!(runtime.contains(function.as_str()), "{function}");
                    seen += 1;
                }
            }
        }
        assert_eq!(seen, 46, "11 and 12 methods, each for both kinds of keys");
    }
}
