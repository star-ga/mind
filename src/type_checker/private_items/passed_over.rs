// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A call that means a function of std or of the language, where another file of the program has a
//! function of that name without `pub`. Release 0.10.8 took the one of the program in an MLIR
//! build, so the program can print another number now: the warning names both. The call itself does
//! not change.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use super::files;
use crate::project::active_module_table as table;
use crate::project::module_table::ModuleTable;
use crate::project::program_names::is_variant;

/// The words for a call of `name` that passes over a function of another file; `None` where no file
/// of the program has one, or where one of them has it with `pub`.
pub(super) fn text(name: &str) -> Option<String> {
    if is_variant(name) {
        return None;
    }
    let (std, own) = table::with(|t| candidates(t?, name))?;
    let meant = match std {
        Some(module) => format!("the function of `{module}`"),
        None => "the function of the language".to_string(),
    };
    Some(format!(
        "`{name}` is {meant} here, and not the one of {}, which has no `pub`: release 0.10.8 could \
         take that one; give it another name",
        files(&own)
    ))
}

/// The std module in sight that has the function `name`, and the files of the program that have
/// one, each without `pub`.
fn candidates(t: &ModuleTable, name: &str) -> Option<(Option<String>, Vec<String>)> {
    let all = t.exported_fn_candidate_refs(name);
    let modules = all.into_iter().map(|(module, _)| module);
    let (std, own): (Vec<&str>, Vec<&str>) = modules.partition(|m| m.starts_with("std."));
    if own.is_empty() || !own.iter().all(|module| t.is_unshown(module, name)) {
        return None;
    }
    let std = std.into_iter().find(|module| table::std_in_sight(module));
    let owned = |module: &str| module.to_string();
    Some((std.map(owned), own.into_iter().map(owned).collect()))
}
