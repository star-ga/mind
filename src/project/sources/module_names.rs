// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! One module name means one file (`E2046`). Which of two files an import means is no choice of
//! the compiler: every command refuses the project and names both.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Result;

use super::{is_reserved_root_stem, module_path_of};

/// The code of the refusal.
pub(crate) const TWO_FILES: &str = "E2046";

/// The refusal, which keeps its code on the way through an `anyhow` error.
#[derive(Debug, thiserror::Error)]
#[error("[{TWO_FILES}] {0}")]
pub(crate) struct TwoFiles(String);

impl TwoFiles {
    pub(crate) fn error(text: String) -> anyhow::Error {
        anyhow::Error::new(Self(text))
    }

    /// The text without the code, when `error` is this refusal.
    pub(crate) fn of(error: &anyhow::Error) -> Option<&str> {
        let mut chain = error.chain();
        chain.find_map(|cause| cause.downcast_ref::<Self>().map(|two| two.0.as_str()))
    }
}

/// The refusal of `one` and `other`, which both have the module path `key`.
pub(crate) fn same_key(key: &str, one: &Path, other: &Path) -> anyhow::Error {
    let (first, second) = if one.as_os_str() <= other.as_os_str() {
        (one, other)
    } else {
        (other, one)
    };
    TwoFiles::error(format!(
        "multiple project sources resolve to module path {key}: `{}` and `{}`. An import can mean \
         either file: rename one of the two",
        first.display(),
        second.display()
    ))
}

/// The module path of the file `second`, when it and `first` are two root files (`main`, `lib` or
/// `mod`) of one folder, whose module path `key` is. No import can write it.
pub(crate) fn second_root(key: &str, first: &Path, second: &Path) -> Option<String> {
    let stem = |file: &Path| {
        let stem = file.file_stem()?.to_str()?;
        is_reserved_root_stem(stem).then(|| stem.to_string())
    };
    let (one, other) = (stem(first)?, stem(second)?);
    let folder = |file: &Path| file.parent()?.canonicalize().ok();
    let beside = first.parent() == second.parent() || folder(first)? == folder(second)?;
    (beside && one != other).then(|| format!("{key}/{other}"))
}

/// Is `module` the path of a root file of the program, which no import names?
#[cfg(all(feature = "std-surface", feature = "cross-module-imports"))]
pub(crate) fn is_root(module: &str) -> bool {
    module == "crate" || module.contains('/')
}

/// Refuse two of `files` with one module path below `root`. The walk lists one file once under one
/// name. The root files beside the `entry` all have the path of their folder: they stay when no
/// file has an import of it, which `imported` says, and each has a path of its own then
/// ([`second_root`]).
pub(super) fn one_file_each<'a>(
    files: impl IntoIterator<Item = &'a PathBuf>,
    root: &Path,
    entry: &Path,
    imported: impl Fn(&str) -> bool,
) -> Result<()> {
    let mut files: Vec<&PathBuf> = files.into_iter().collect();
    files.sort_by(|a, b| a.as_os_str().cmp(b.as_os_str()));
    let mut taken = BTreeMap::<String, &PathBuf>::new();
    for file in files {
        let key = module_path_of(file, root);
        let Some(first) = taken.get(&key) else {
            taken.insert(key, file);
            continue;
        };
        let of_entry = |file: &Path| second_root(&key, entry, file).is_some();
        let roots = second_root(&key, first, file).is_some() && (of_entry(first) || of_entry(file));
        // Without a root file as the entry the crate root has `build_refusals::reserved_root_name`.
        let stays = if roots {
            !imported(&key)
        } else {
            key == "crate"
        };
        if !stays {
            return Err(same_key(&key, first, file));
        }
    }
    Ok(())
}
