// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The constants behind the root file, which the table has as `crate`.
//
// Rust today; the MIND replacement is the module table of the self-hosted checker.

use super::{ModuleTable, given_on};
use crate::type_checker::qualified_imports::Member;

impl ModuleTable {
    /// Does the root file have the constant `name`, or give it on, and no other module one of that
    /// name? Exported or not: lowering has the bare name, and it finds both.
    pub(crate) fn root_has_constant(&self, name: &str) -> bool {
        let asked = (name.to_string(), Member::Constant);
        let modules = self.modules.iter();
        let mut owners = modules.filter(|(_, m)| m.names.defined.contains(&asked));
        let (Some((owner, _)), None) = (owners.next(), owners.next()) else {
            return false;
        };
        let given = || given_on(Some(self), vec!["crate".to_string()], &asked).contains(owner);
        owner == "crate" || given()
    }
}
