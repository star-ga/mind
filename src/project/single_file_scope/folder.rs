// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The knowledge that the files of a checked folder share.

use std::path::{Path, PathBuf};

use super::{ConstsGuard, ProjectTableGuard};
use crate::ir::GlobalEnums;
use crate::project::module_table::{ModuleTable, is_reserved_root_stem, module_path_of};
use crate::project::one_read::Shared;
use crate::project::sources::module_names::second_root;

/// The module path below `root` of `path`, one of the checked `paths`. Of two root files of one folder
/// the last one has the path of the folder.
pub(super) fn module_name(path: &Path, paths: &[PathBuf], root: &Path) -> String {
    let key = module_path_of(path, root);
    let stem = path.file_stem().and_then(|stem| stem.to_str());
    if !stem.is_some_and(is_reserved_root_stem) {
        return key;
    }
    let mut later = paths.iter().rev().take_while(|other| *other != path);
    let own = later.find_map(|other| second_root(&key, other, path));
    own.unwrap_or(key)
}

/// Install `table` and `enums` of the files `parsed`, and the values of their constants: a check asks
/// whether an imported one is below 0. Each file stays a program of its own.
pub(super) fn install(
    table: ModuleTable,
    enums: GlobalEnums,
    parsed: &[(String, Shared)],
) -> ProjectTableGuard {
    if let Some(files) = &enums.string_project {
        files.are_programs_of_their_own();
    }
    let (consts, _ambiguous) = crate::project::build_project_consts(&table, None, parsed);
    let mut guard = ProjectTableGuard::install_with_enums(table, enums);
    guard._consts = Some(ConstsGuard::install(&consts));
    guard
}
