// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Why the variant of an enum of another module that a file writes is none.

use super::{Registry, current_module_path, is_bare_name};

/// A bare-headed `Enum::Variant` path that names a project enum but cannot be
/// resolved from the module that writes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BareVariantProblem {
    NotVisible,
    Ambiguous,
    UnknownVariant,
}

/// Why the variant `path` of another module, with the module in front, is none in a pattern of the
/// current module, which imports `imports`. The matched value gives a bare variant its enum, also
/// one that this module does not see: the build has no tag for that one.
pub(crate) fn far_variant_problem(path: &str, imports: &[String]) -> Option<String> {
    let current = current_module_path();
    crate::ir::with_global_enums(|g| {
        let registry = &g.qualified;
        if !registry.is_canonical_variant(path) {
            return Some(format!("unknown module-qualified enum variant `{path}`"));
        }
        let (key, variant) = path.rsplit_once("::")?;
        let seen = registry.visible_enum_keys(imports, Some(current.as_deref()?));
        (!seen.contains(key))
            .then(|| format!("enum variant `{variant}` is not visible in this module"))
    })
}

impl Registry {
    /// Why a bare-headed `Enum::Variant` path that names ANOTHER module's enum
    /// cannot be lowered, or `None` when it resolves or names no project enum.
    /// `declared_locally` is true when the writing module declares a type of
    /// that name (lexical precedence; checked by the resolver instead). Lets
    /// the checker refuse with a located diagnostic where lowering would
    /// otherwise stop at its fail-closed panic.
    pub(crate) fn bare_variant_problem(
        &self,
        path: &str,
        imports: &[String],
        declared_locally: bool,
    ) -> Option<BareVariantProblem> {
        let (head, variant) = path.split_once("::")?;
        if head.contains('.') && !variant.contains("::") {
            // `lib.Enum::Variant`: the enum is known, so its variants are.
            let key = self.resolve_type_in(head, imports, current_module_path().as_deref())?;
            let known = self.variant_tags.contains_key(&format!("{key}::{variant}"));
            return (!known).then_some(BareVariantProblem::UnknownVariant);
        }
        // The variants of the built-in ones are always there; another one names an own enum.
        let built_in = matches!(
            (head, variant),
            ("Option", "Some" | "None") | ("Result", "Ok" | "Err")
        );
        if declared_locally || !is_bare_name(head) || variant.contains("::") || built_in {
            return None;
        }
        let project_enum = || {
            self.type_keys
                .keys()
                .any(|source| source.rsplit_once('.').is_some_and(|(_, n)| n == head))
        };
        match self.imported_enum_key(head, imports) {
            Ok(Some(key)) => (!self.variant_tags.contains_key(&format!("{key}::{variant}")))
                .then_some(BareVariantProblem::UnknownVariant),
            Ok(None) => None,
            Err(0) => project_enum().then_some(BareVariantProblem::NotVisible),
            Err(_) => project_enum().then_some(BareVariantProblem::Ambiguous),
        }
    }
}
