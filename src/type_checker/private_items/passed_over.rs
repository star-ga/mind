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
use crate::project::module_table::{ModuleTable, members::unexported};
use crate::project::program_names::late_std::giver;

/// The names of the language that an MLIR build of 0.10.8 gave to a function which its file leaves
/// out of an export list.
const OF_LANGUAGE: [&str; 3] = ["abs", "max", "pow"];

/// Can a call of the open program pass over such a function?
pub(super) fn is_possible(t: &ModuleTable) -> bool {
    OF_LANGUAGE
        .iter()
        .any(|name| !unexported(t, name).is_empty())
}

/// The words for a call of `name` that passes over a function of another file; `None` where it
/// means what it meant in 0.10.8.
pub(super) fn text(name: &str) -> Option<String> {
    let (meant, own, why) = match giver(name).filter(|module| table::std_in_sight(module)) {
        Some(module) => {
            let own = table::with(|t| without_pub(t?, name))?;
            (format!("the function of `{module}`"), own, "has no `pub`")
        }
        None if OF_LANGUAGE.contains(&name) => {
            // Where another file gives one with `pub`, the call means that one.
            let alone = |t: &&ModuleTable| without_pub(t, name).is_some();
            let own = table::with(|t| t.filter(alone).map(|t| unexported(t, name)))?;
            let why = "is not in its `export` list";
            ("the function of the language".to_string(), own, why)
        }
        None => return None,
    };
    (!own.is_empty()).then(|| {
        let of = files(&own);
        format!(
            "`{name}` is {meant} here, and not the one of {of}, which {why}: release 0.10.8 took \
             that one in an MLIR build; give it another name"
        )
    })
}

/// The files of the program that have the function `name`, when each has it without `pub`.
fn without_pub(t: &ModuleTable, name: &str) -> Option<Vec<String>> {
    let all = t.exported_fn_candidate_refs(name).into_iter();
    let own = all.map(|(module, _)| module.to_string());
    let own: Vec<String> = own.filter(|module| !module.starts_with("std.")).collect();
    let kept = own.iter().all(|module| t.is_unshown(module, name));
    kept.then_some(own)
}
