// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The keys of the `[dependencies]` and `[targets.*]` tables of `Mind.toml`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub(crate) mod toml_forms;

/// The keys `DependencySpec` reads.
const DEPENDENCY_KEYS: [&str; 7] = ["branch", "features", "git", "path", "rev", "tag", "version"];

/// The keys `TargetConfig` reads.
const TARGET_KEYS: [&str; 8] = [
    "arch",
    "backend",
    "compute",
    "native_sources",
    "output",
    "simd",
    "sources",
    "target",
];

type Tables = BTreeMap<String, toml::Value>;

/// The names of the keys of a table value, sorted; none for another value.
fn keys(value: &toml::Value) -> BTreeSet<&str> {
    let table = value.as_table().into_iter().flatten();
    table.map(|(key, _)| key.as_str()).collect()
}

/// Name each key that is not read in a warning, with the valid keys of a dependency: a misspelled
/// `version`, `rev` or `path` selects other sources than the manifest asks for. So is an unknown
/// key of a target block, and a `git` key beside a `path`.
///
/// deferred: an unknown key of a dependency is to be refused, a warning here because a manifest
/// that builds today stays accepted in a patch release — upgrade path: return an error in 0.11.
/// deferred: `triple` in a target block is to be refused, or read as `target`; ignored as before
/// with a warning, for the same reason — upgrade path: decide in 0.11.
pub(super) fn check(text: &str, manifest: &Path) {
    #[derive(serde::Deserialize)]
    struct Root {
        #[serde(default)]
        dependencies: Tables,
        #[serde(default)]
        targets: Tables,
    }
    let Ok(root) = toml::from_str::<Root>(text) else {
        return; // the manifest parse reports it
    };
    for (name, spec) in &root.dependencies {
        let found = keys(spec);
        for key in &found {
            if !DEPENDENCY_KEYS.contains(key) {
                warn(
                    manifest,
                    format!(
                        "dependency `{name}` has the unknown key `{key}`, which is ignored \
                         (valid keys: {})",
                        DEPENDENCY_KEYS.join(", ")
                    ),
                );
            }
        }
        if found.contains("path") && found.contains("git") {
            warn(
                manifest,
                format!(
                    "dependency `{name}`: `path` is used for a module that only it gives, else `git`"
                ),
            );
        }
    }
    for (name, block) in &root.targets {
        for key in keys(block) {
            if key == "triple" {
                warn(
                    manifest,
                    format!("`triple` in [targets.{name}] is ignored: write `target`"),
                );
            } else if !TARGET_KEYS.contains(&key) {
                warn(
                    manifest,
                    format!("unknown key `{key}` in [targets.{name}] of Mind.toml is ignored"),
                );
            }
        }
    }
}

/// Print `message` once per manifest and run.
pub(super) fn warn(manifest: &Path, message: String) {
    static SEEN: Mutex<BTreeSet<(PathBuf, String)>> = Mutex::new(BTreeSet::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.insert((manifest.to_path_buf(), message.clone())) {
        crate::diagnostics::build_warnings::say(&format!("warning[manifest]: {message}"));
    }
}

/// The test name filter of the command line, and the thread count of `mindc test`: the command
/// line, else the `[test]` table of the project of the current directory.
///
/// deferred: the filter of the table is to be applied, a warning here because such a manifest ran
/// every test, and a failure in one of them must not vanish in a patch release — upgrade path:
/// apply it in 0.11.
pub fn test_settings(filter: Option<&str>, threads: usize) -> (String, usize) {
    let root = super::governing_project_root().ok();
    let manifest = root.and_then(|root| match super::load_manifest(&root) {
        Ok(manifest) => Some(manifest),
        Err(e) => {
            eprintln!("warning[test]: the [test] table is not read: {e}");
            None
        }
    });
    let table = manifest.map(|manifest| manifest.test).unwrap_or_default();
    if table.timeout != super::TestConfig::default().timeout {
        eprintln!("warning[test]: `timeout` of [test] is not enforced: a test runs to its end");
    }
    if filter.is_none() && !table.filter.is_empty() {
        eprintln!(
            "warning[test]: the filter `{0}` of [test] in Mind.toml is not applied, every test \
             runs: `mindc test --filter {0}` applies it",
            table.filter
        );
    }
    let filter = filter.unwrap_or_default().to_string();
    let threads = match threads {
        0 if !table.parallel => 1,
        0 => table.threads as usize,
        given => given,
    };
    (filter, threads)
}
