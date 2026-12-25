// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declared types of a function of the module that is lowered.

use crate::ast::TypeAnn;
use crate::eval::type_aliases::LocalTypeAliases;

/// `ty` through the aliases of the module; an alias of another module (`types.Hash`) is read
/// when it stands for a scalar, as the signature that the importers of the function see.
pub(super) fn declared_of(aliases: &LocalTypeAliases, ty: &TypeAnn) -> TypeAnn {
    #[cfg(feature = "cross-module-imports")]
    {
        let far = aliases.resolve_with_imports(ty);
        if crate::project::module_table::foreign_aliases::is_scalar(&far) {
            return far;
        }
    }
    aliases.resolve(ty)
}
