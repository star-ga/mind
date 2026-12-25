// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The payload types of a variant, read in the module that declares its enum.

use crate::ast::TypeAnn;

/// The payload `types` of the variant `key`, read in the module that declares its enum: an
/// alias of that module is not the alias of the same name in the module that matches.
pub(crate) fn owners_types(key: &str, types: &[TypeAnn]) -> Vec<TypeAnn> {
    #[cfg(feature = "cross-module-imports")]
    {
        use crate::qualified_enums::{canonical_type_from, declaring_module};
        let owner = key
            .rsplit_once("::")
            .and_then(|(of, _)| match of.rsplit_once("::") {
                Some((module, _)) => Some(module.to_string()),
                None => declaring_module(of),
            });
        if let Some(owner) = owner.filter(|owner| !owner.starts_with("std.")) {
            let read = |ty| canonical_type_from(ty, &owner);
            return types.iter().map(read).collect();
        }
    }
    let _ = key;
    types.to_vec()
}
