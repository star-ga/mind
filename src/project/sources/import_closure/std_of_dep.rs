// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `std.<m>` is one module for the whole program, and only the root package may replace it. A path
//! dependency can have a `std/<m>.mind` of its own, which its files import as `crate.std.<m>`. When
//! another import of the program asks for `std.<m>`, that one name would mean two modules.

use std::collections::BTreeSet;
use std::path::PathBuf;

use anyhow::{Result, anyhow};

use super::declared_imports;
use crate::project::one_read;
use crate::project::path_deps::DepRoot;
use crate::project::sources::module_path_of;

/// True when a file with this text is another module than the `std.<module>` of this mindc. A builtin
/// module has no text, so each file is another one. A mindc without the std bundle has no modules.
#[cfg(any(feature = "cross-module-imports", feature = "std-surface"))]
fn replaces(module: &str, text: &str) -> bool {
    use crate::project::stdlib::{is_shipped_std_module, std_source};
    let name = format!("std.{module}");
    is_shipped_std_module(&name) && std_source(&name) != Some(text)
}

#[cfg(not(any(feature = "cross-module-imports", feature = "std-surface")))]
fn replaces(_module: &str, _text: &str) -> bool {
    false
}

/// Refuse a file of a dependency that is part of the build as `crate.std.<m>` and is not the
/// `std.<m>` of this mindc, when a file of the build imports `std.<m>`.
pub(super) fn check(
    deps: &[DepRoot],
    walked: &[PathBuf],
    included: &BTreeSet<usize>,
    primary_len: usize,
) -> Result<()> {
    let text = |at: usize| std::fs::read_to_string(&walked[at]).unwrap_or_default();
    let imports = |at: usize| declared_imports(&one_read::source(&walked[at], &text(at)));
    for &index in included.range(primary_len..) {
        let file = &walked[index];
        let Some(dep) = deps.iter().find(|dep| file.starts_with(&dep.root)) else {
            continue;
        };
        let key = module_path_of(file, &dep.root);
        let Some(module) = key.strip_prefix("crate.std.") else {
            continue;
        };
        if !replaces(module, &text(index)) {
            continue;
        }
        let asks =
            |path: &Vec<String>| path[0] == "std" && path.get(1).is_some_and(|m| m == module);
        let user = included.iter().find(|&&at| imports(at).iter().any(asks));
        if let Some(&user) = user {
            return Err(anyhow!(
                "{} imports `std.{module}`, and {} of path dependency `{}` has the name of that \
                 module: only the root package may replace a `std.` module, so \
                 rename the file of the dependency",
                walked[user].display(),
                file.display(),
                dep.name
            ));
        }
    }
    Ok(())
}
