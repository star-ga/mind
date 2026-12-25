// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The variants of `Result` and `Option` in the tree evaluator.
//!
//! The compiled build resolves a bare `Ok` / `Err` / `Some` / `None` to the
//! prelude variant `Result::Ok` / `Option::Some` (`lower::resolve_bare_variant`:
//! a bare name with one owner is that owner), builds the same boxed record for either spelling,
//! and tests the same tag in a `match` arm. The evaluator keeps the spelling it
//! was given in the [`Value::Enum`](super::Value) it builds, so two spellings of
//! one variant must compare equal here, at construction and at every pattern.

/// Is `callee` a `Result` constructor call (`Ok(..)` / `Err(..)`, bare or
/// qualified)? A qualified `Result::Ok(..)` already carries `::`.
pub(super) fn is_result_ctor(callee: &str) -> bool {
    matches!(callee, "Ok" | "Err")
}

/// The qualified prelude spelling of a bare `Ok` / `Err` / `Some` / `None`;
/// every other name is returned as written.
pub(super) fn qualified(name: &str) -> &str {
    match name {
        "Ok" => "Result::Ok",
        "Err" => "Result::Err",
        "Some" => "Option::Some",
        "None" => "Option::None",
        other => other,
    }
}

/// The key of the built-in variant with the bare name `name`.
#[cfg(feature = "std-surface")]
pub(super) fn built_in_key(name: &str) -> Option<&str> {
    Some(qualified(name)).filter(|key| *key != name)
}

/// Does the variant of an evaluated enum value (`variant`) name the same
/// variant as a pattern path (`path`)? Equal spellings match, and so do the
/// bare and qualified spellings of a `Result` or an `Option` variant.
pub(super) fn same_variant(variant: &str, path: &str) -> bool {
    variant == path || qualified(variant) == qualified(path)
}

#[cfg(feature = "std-surface")]
thread_local! {
    /// Has the program's own `Result`, its own `Option`, a variant with a payload in the module
    /// that is lowered?
    static OWN_BOXED: std::cell::Cell<[bool; 2]> = const { std::cell::Cell::new([false; 2]) };
}

#[cfg(feature = "std-surface")]
pub(super) fn set_own_boxed(family: &str, boxed: bool) {
    let mut all = OWN_BOXED.get();
    all[usize::from(family == "Option")] = boxed;
    OWN_BOXED.set(all);
}

/// Is `key` a variant of a `Result` or `Option` of the program that has no payload? Its enum
/// only shares the name with the boxed one of the prelude, so its value is the bare tag. A
/// variant of the prelude keeps its box.
#[cfg(feature = "std-surface")]
pub(super) fn own_fieldless(key: &str) -> bool {
    let Some((name, variant)) = key.rsplit_once("::") else {
        return false;
    };
    let prelude: [&str; 2] = match name {
        "Result" => ["Ok", "Err"],
        "Option" => ["Some", "None"],
        _ => return false,
    };
    !prelude.contains(&variant)
        && !OWN_BOXED.get()[usize::from(name == "Option")]
        && !crate::ir::with_global_enums(|g| g.boxed.contains(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bare_and_qualified_result_variants_are_one_variant() {
        assert!(same_variant("Ok", "Ok"));
        assert!(same_variant("Ok", "Result::Ok"));
        assert!(same_variant("Result::Err", "Err"));
        assert!(!same_variant("Ok", "Err"));
        assert!(!same_variant("Ok", "Result::Err"));
    }

    #[test]
    fn bare_and_qualified_option_variants_are_one_variant() {
        assert!(same_variant("Some", "Option::Some"));
        assert!(same_variant("Option::Some", "Some"));
        assert!(same_variant("None", "Option::None"));
        assert!(same_variant("Option::None", "None"));
        assert!(!same_variant("Some", "Option::None"));
        assert!(!same_variant("Some", "Result::Ok"));
    }

    #[test]
    fn other_variants_keep_exact_spelling() {
        assert!(same_variant("Mode::On", "Mode::On"));
        assert!(!same_variant("Mode::On", "On"));
        assert!(!same_variant("Some", "Opt::Some"));
        assert!(!same_variant("Opt::None", "None"));
        assert!(!same_variant("Other::Ok", "Ok"));
    }

    #[test]
    fn only_ok_and_err_are_result_constructors() {
        assert!(is_result_ctor("Ok") && is_result_ctor("Err"));
        assert!(
            !is_result_ctor("Okay") && !is_result_ctor("Some") && !is_result_ctor("Result::Ok")
        );
    }
}
