// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0

//! WHERE a build's artifact goes and WHAT it is called — the one owner.
//!
//! Both facts had two owners that disagreed, and both splits reached disk: the
//! NAME was derived from `[package] name` by `build::run_build` and from
//! `[build] output` (serde default `"app"`) by
//! [`crate::project::build_project`], so the spelling depended on whether the
//! host had a native backend; the `target/<profile>/` DIRECTORY was spelled out
//! separately in `build::default_artifact_path` and in that same function, so a
//! change to the layout had to be made twice or not at all.
//!
//! Everything below the artifact's own extension lives here. The emit-aware
//! caller still owns the decoration (`lib….so` / `.o`), because that is a fact
//! about the emit kind, not about the project.

#[cfg(feature = "cross-module-imports")]
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

use super::ProjectManifest;

/// The `[targets.<name>]` block a build reads when the caller named no target.
///
/// One owner for the fallback block name: [`crate::project::build_project`] and
/// [`artifact_stem`] must agree on WHICH block is consulted, or a
/// `[targets.cpu] output` would be honoured by one and not the other — the same
/// class of split the artifact name itself suffered.
pub const DEFAULT_TARGET_BLOCK: &str = "cpu";

/// The artifact NAME STEM — no directory, no extension. The ONE owner.
///
/// RFC 0008 §3 precedence, highest first:
///
/// 1. `[targets.<target_name>] output` — a block may rename its own artifact;
/// 2. `[build] output` — the project-wide declaration;
/// 3. `[package] name` — the documented default.
///
/// `target_name` is the caller's `--target` / selected block name; `None` means
/// none was selected and [`DEFAULT_TARGET_BLOCK`] is consulted, exactly as
/// [`crate::project::build_project`] does.
///
/// # Why this exists
///
/// The stem had two owners that disagreed. `build::run_build` derived it from
/// `package.name` and ignored `[build] output` outright; `build_project`
/// derived it from `[build] output`, whose default was the literal `"app"`.
/// Both names reached disk from one manifest — the orchestrator renamed the
/// compile path's file to its own spelling on success, while a build refused
/// before that rename (no native backend, `E5003`) left the OTHER spelling
/// behind. So the artifact's name depended on a host capability, a declared
/// `[build] output` silently did nothing, and every downstream reader had to
/// pick one of two rules to hand-type.
pub fn artifact_stem<'a>(manifest: &'a ProjectManifest, target_name: Option<&str>) -> &'a str {
    select_stem(manifest, target_name).0
}

/// The stem [`artifact_stem`] selects and the manifest key it came from, so a
/// refusal can name the key. The ONE place the precedence is written.
fn select_stem<'a>(manifest: &'a ProjectManifest, target_name: Option<&str>) -> (&'a str, String) {
    let block_name = target_name.unwrap_or(DEFAULT_TARGET_BLOCK);
    if let Some(output) = manifest
        .targets
        .get(block_name)
        .and_then(|block| block.output.as_deref())
    {
        return (output, format!("[targets.{block_name}] output"));
    }
    match manifest.build.output.as_deref() {
        Some(output) => (output, "[build] output".to_string()),
        None => (&manifest.package.name, "[package] name".to_string()),
    }
}

/// True for exactly one normal path component: no separator, not `.` or `..`,
/// not empty, no NUL, no drive or root prefix.
fn is_one_path_component(name: &str) -> bool {
    if name.is_empty() || name.contains(['/', '\\', '\0']) {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(part)) if part == name)
        && components.next().is_none()
}

/// [`artifact_stem`], refused unless it is ONE normal path component.
///
/// The stem is joined onto `target/<profile>/`; a stem that is a path (`..`,
/// an absolute path, a separator) leaves that folder, so `mindc build` would
/// overwrite or delete a file outside the project. Every route that derives an
/// artifact path from the manifest calls this, the native one included. The
/// error names the manifest key.
pub fn checked_artifact_stem<'a>(
    manifest: &'a ProjectManifest,
    target_name: Option<&str>,
) -> Result<&'a str, String> {
    let (stem, key) = select_stem(manifest, target_name);
    if is_one_path_component(stem) {
        Ok(stem)
    } else {
        Err(format!(
            "{key} {stem:?} must be one normal path component \
             (no separator, not \".\" or \"..\", not empty)"
        ))
    }
}

/// The directory a build of this profile writes its artifact into —
/// `<project_root>/target/{release,debug}`, cargo's convention so both can
/// coexist in one tree.
///
/// One owner for the same reason [`artifact_stem`] is one: the compile path and
/// the `mindc build` orchestrator must resolve the SAME directory, or the file
/// one of them writes is not the file the other reports. Creating the directory
/// stays with the caller — a resolver that touches the filesystem cannot be
/// asked "where would this go" without side effects.
pub fn artifact_dir(project_root: &Path, release: bool) -> PathBuf {
    project_root.join("target").join(profile_name(release))
}

/// The profile directory's NAME — the leaf [`artifact_dir`] appends, and the
/// string a verbose build REPORTS.
///
/// Split out so the reported profile and the written directory cannot disagree:
/// a build that prints `debug` and writes `release/` is the same two-owner
/// defect as the artifact name, one level down.
pub fn profile_name(release: bool) -> &'static str {
    if release { "release" } else { "debug" }
}

/// Is `file` below a nested folder of `root` named `target`? Earlier releases read no such folder,
/// so a module there is known by its full path only: its file name makes no name ambiguous.
pub(super) fn below_target(file: &Path, root: &Path) -> bool {
    let dir = file.strip_prefix(root).ok().and_then(Path::parent);
    dir.is_some_and(|dir| dir.iter().any(|part| part == "target"))
}

/// The file name that the module of `key` is also known by: none below a nested `target` folder.
/// A key with a whole path is of a file outside of each source root. A link brought it in, so its
/// folders say nothing.
pub(super) fn bare_name(key: &str) -> Option<&str> {
    let linked = key.contains(['/', '\\']);
    let mut parts = key.rsplit('.');
    let last = parts.next()?;
    (linked || !parts.any(|part| part == "target")).then_some(last)
}

/// Module an import path links. Exact key, then the `crate.` key, then (only
/// for one segment) `unique_stem`. A longer path that is not itself a module
/// uses the longest prefix that is a module, so an item path links the module
/// that defines the item instead of matching nothing.
pub(super) fn resolve_import_module(
    path: &[String],
    has_module: impl Fn(&str) -> bool,
    unique_stem: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    if path.is_empty() || matches!(path.first().map(String::as_str), Some("std")) {
        return None;
    }
    let module_key = |key: &str| -> Option<String> {
        if has_module(key) {
            return Some(key.to_string());
        }
        if !key.starts_with("crate.") {
            let prefixed = format!("crate.{key}");
            if has_module(&prefixed) {
                return Some(prefixed);
            }
        }
        None
    };
    if let Some(found) = module_key(&path.join(".")) {
        return Some(found);
    }
    if path.len() == 1 {
        return unique_stem(&path[0]);
    }
    for end in (1..path.len()).rev() {
        if let Some(found) = module_key(&path[..end].join(".")) {
            return Some(found);
        }
    }
    None
}

/// Add `pub import` targets of `start` to `owner`'s collision map. A direct
/// import of the same path keeps the target already recorded. Cycles stop.
#[cfg(feature = "cross-module-imports")]
pub(super) fn extend_public_import_targets(
    owner: &str,
    start: &str,
    public_imports: &BTreeMap<String, Vec<Vec<String>>>,
    resolve: impl Fn(&[String]) -> Option<String>,
    resolved: &mut BTreeMap<(String, Vec<String>), String>,
) {
    let mut seen = BTreeSet::from([start.to_string()]);
    let mut queue = vec![start.to_string()];
    while let Some(module_key) = queue.pop() {
        let Some(paths) = public_imports.get(&module_key) else {
            continue;
        };
        for path in paths {
            let Some(next) = resolve(path) else {
                continue;
            };
            resolved
                .entry((owner.to_string(), path.clone()))
                .or_insert_with(|| next.clone());
            if seen.insert(next.clone()) {
                queue.push(next);
            }
        }
    }
}

#[cfg(test)]
mod stem_tests {
    use super::*;

    fn manifest_with(
        name: &str,
        build_output: Option<&str>,
        cpu_output: Option<&str>,
    ) -> ProjectManifest {
        let mut text = format!("[package]\nname = {name:?}\nversion = \"0.1.0\"\n\n[build]\n");
        if let Some(output) = build_output {
            text.push_str(&format!("output = {output:?}\n"));
        }
        if let Some(output) = cpu_output {
            text.push_str(&format!(
                "\n[targets.cpu]\nbackend = \"cpu\"\noutput = {output:?}\n"
            ));
        }
        toml::from_str(&text).expect("manifest")
    }

    #[test]
    fn a_stem_is_one_normal_path_component() {
        for bad in ["", ".", "..", "a/b", "../x", "/abs/x", "a\\b", "./x", "x/"] {
            let m = manifest_with("pkg", Some(bad), None);
            let err = checked_artifact_stem(&m, None).expect_err(bad);
            assert!(err.contains("[build] output"), "{bad:?}: {err}");
        }
        for good in ["app", "my-pkg", "a.b", ".hidden", "..."] {
            let m = manifest_with("pkg", Some(good), None);
            assert_eq!(checked_artifact_stem(&m, None), Ok(good));
        }
    }

    #[test]
    fn a_nul_byte_is_not_a_path_component() {
        // TOML cannot spell it, but the resolver judges any string.
        assert!(!is_one_path_component("x\0y"));
        assert!(is_one_path_component("xy"));
    }

    #[test]
    fn the_refusal_names_the_key_that_supplied_the_stem() {
        let m = manifest_with("pkg", Some("fine"), Some("../x"));
        let err = checked_artifact_stem(&m, None).unwrap_err();
        assert!(err.contains("[targets.cpu] output"), "{err}");
        let m = manifest_with("../evil", None, None);
        let err = checked_artifact_stem(&m, None).unwrap_err();
        assert!(err.contains("[package] name"), "{err}");
        // A block that is not selected is not consulted: `gpu` is not `cpu`.
        let m = manifest_with("pkg", None, Some("../x"));
        assert_eq!(checked_artifact_stem(&m, Some("gpu")), Ok("pkg"));
    }

    #[test]
    fn the_checked_stem_is_the_stem_when_it_is_valid() {
        let m = manifest_with("pkg", Some("chosen"), Some("cpu_named"));
        assert_eq!(checked_artifact_stem(&m, None), Ok(artifact_stem(&m, None)));
    }
}
