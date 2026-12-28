// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The knowledge that the files of a checked folder share.

use super::{ConstsGuard, ProjectTableGuard};
use crate::ast::Module;
use crate::ir::GlobalEnums;
use crate::project::module_table::ModuleTable;

/// Install `table` and `enums` of the files `parsed`, and the values of their constants: a check asks
/// whether an imported one is below 0. Each file stays a program of its own.
pub(super) fn install(
    table: ModuleTable,
    enums: GlobalEnums,
    parsed: &[(String, Module)],
) -> ProjectTableGuard {
    if let Some(files) = &enums.string_project {
        files.are_programs_of_their_own();
    }
    let (consts, _ambiguous) = crate::project::build_project_consts(&table, None, parsed);
    let mut guard = ProjectTableGuard::install_with_enums(table, enums);
    guard._consts = Some(ConstsGuard::install(&consts));
    guard
}
