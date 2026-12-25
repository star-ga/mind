// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Two files can have one module path (`a.mind` beside `a/mod.mind`). When both give a function
//! of one name, an import of that path could mean either one, so the build refuses the program.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Result, anyhow};

use super::{collect_module_exports, is_reserved_root_stem};

/// Refuse the `(file, source)` list when two files of one module path give one function name.
pub(crate) fn refuse<'a>(sources: impl Iterator<Item = (&'a Path, &'a str)>) -> Result<()> {
    let mut given: BTreeMap<_, BTreeSet<String>> = BTreeMap::new();
    for (path, text) in sources {
        // `main`, `lib` and `mod` are the module of their folder.
        let stem = path.file_stem().and_then(|stem| stem.to_str());
        let module_of = match path.parent() {
            Some(folder) if stem.is_some_and(is_reserved_root_stem) => folder.to_path_buf(),
            _ => path.with_extension(""),
        };
        // A file that does not parse is reported by the build.
        let Ok(module) = crate::parser::parse(text) else {
            continue;
        };
        let exports = collect_module_exports("", &module);
        let shown = exports.exported_fns.iter().map(|f| &f.name);
        let shown: BTreeSet<String> = shown
            .filter(|name| !exports.unshown.contains(name))
            .cloned()
            .collect();
        let before = given.entry(module_of).or_default();
        if let Some(name) = shown.intersection(before).next() {
            return Err(anyhow!(
                "`{}` and another file of the same module path both give the function `{name}`: \
                 an import of that path could mean either one. Rename one of the two files.",
                path.display()
            ));
        }
        before.extend(shown);
    }
    Ok(())
}
