// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! `[workspace]` member patterns: checks, expansion and glob match.

use super::WorkspaceError;
use std::fs;
use std::path::{Component, Path, PathBuf};

/// Longest `members` or `exclude` pattern accepted from a manifest.
const MAX_PATTERN_BYTES: usize = 4096;

/// Refuse a pattern that is too long.
pub(super) fn check_patterns(members: &[String], exclude: &[String]) -> Result<(), WorkspaceError> {
    let long = |p: &String| p.len() > MAX_PATTERN_BYTES;
    if members.iter().chain(exclude).any(long) {
        return Err(WorkspaceError::ManifestError(format!(
            "a [workspace] pattern is longer than {MAX_PATTERN_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Warn about each member folder that resolves (by its path or through a link) outside `root`.
/// A folder that does not exist is left to the manifest read.
pub(super) fn warn_outside(root: &Path, dirs: &[PathBuf]) -> Result<(), WorkspaceError> {
    for d in outside(root, dirs)? {
        crate::diagnostics::release_notice::warn(
            "workspace",
            "workspace.member_outside_root",
            &format!("member {} is outside the workspace root", d.display()),
        );
    }
    Ok(())
}

/// The folders of `dirs` that resolve outside `root`.
fn outside<'a>(root: &Path, dirs: &'a [PathBuf]) -> Result<Vec<&'a PathBuf>, WorkspaceError> {
    let root = fs::canonicalize(root);
    let root = root.map_err(|e| WorkspaceError::ManifestError(format!("workspace root: {e}")))?;
    let leaves = |d: &&PathBuf| d.canonicalize().is_ok_and(|r| !r.starts_with(&root));
    Ok(dirs.iter().filter(leaves).collect())
}

/// Expand a member pattern to existing directories under `root`. A literal
/// path (no `*` or `?`) is returned as is: the manifest read checks it.
pub(super) fn expand_glob_pattern(root: &Path, pattern: &str) -> Vec<PathBuf> {
    if !pattern.contains(['*', '?']) {
        return vec![root.join(pattern)];
    }
    // "crates/*" walks `crates` for `*`; a glob before the last `/` walks `root`.
    let glob_free = |p: &usize| !pattern[..*p].contains(['*', '?']);
    let split = pattern.rfind('/').filter(glob_free);
    let (base, tail) = match split {
        Some(p) => (root.join(&pattern[..p]), &pattern[p + 1..]),
        None => (root.to_path_buf(), pattern),
    };
    let Ok(read) = fs::read_dir(&base) else {
        return Vec::new();
    };
    let mut result = Vec::new();
    for path in read.flatten().map(|e| e.path()) {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_dir() && glob_match(tail, &name) {
            result.push(path);
        }
    }
    result.sort(); // deterministic order
    result
}

/// `*` matches any bytes but `/`, `?` one byte but `/`, `**` (and one `/` after it) any bytes.
/// `live[i]`: the pattern read so far matches `text[..i]`. One pass over the
/// pattern with no recursion: at most `pattern.len() * text.len()` steps.
fn glob_match(pattern: &str, text: &str) -> bool {
    let (pat, txt, n) = (pattern.as_bytes(), text.as_bytes(), text.len());
    let (mut live, mut next) = (vec![false; n + 1], vec![false; n + 1]);
    live[0] = true;
    let mut p = 0;
    while p < pat.len() && live.contains(&true) {
        next.fill(false);
        let (deep, star) = (pat[p..].starts_with(b"**"), pat[p] == b'*');
        if deep {
            p += 2 + usize::from(pat.get(p + 2) == Some(&b'/'));
            if p == pat.len() {
                return true;
            }
        }
        let mut on = false;
        for i in 0..=n {
            if star {
                on = (on && (deep || txt[i - 1] != b'/')) || live[i];
                next[i] = on;
            } else if i < n && live[i] {
                next[i + 1] = (pat[p] == b'?' && txt[i] != b'/') || pat[p] == txt[i];
            }
        }
        p += usize::from(!deep);
        std::mem::swap(&mut live, &mut next);
    }
    p == pat.len() && live[n]
}

/// An exclude `prefix` names `rel_path`, a folder above it, or matches it as a glob.
pub(super) fn glob_match_prefix(prefix: &str, rel_path: &str) -> bool {
    let under = rel_path.strip_prefix(prefix);
    under.is_some_and(|r| r.is_empty() || r.starts_with('/')) || glob_match(prefix, rel_path)
}

/// Canonicalize a path using `canonicalize` when the path exists, falling
/// back to `std::path::absolute`-style normalization when it does not.
pub(super) fn canonicalize_best_effort(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| normalize_path(path))
}

/// Normalize a path without hitting the filesystem (removes `.` and `..`
/// components lexically). Used as a fallback when `canonicalize` fails.
fn normalize_path(path: &Path) -> PathBuf {
    let mut components: Vec<Component> = Vec::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(components.last(), Some(Component::Normal(_))) {
                    components.pop();
                } else {
                    components.push(component);
                }
            }
            other => components.push(other),
        }
    }
    components.iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glob_simple_star_matches() {
        assert!(glob_match("*", "anything"));
        assert!(glob_match("lib_*", "lib_one"));
        assert!(glob_match("lib_*", "lib_two"));
        assert!(!glob_match("lib_*", "other_thing"));
    }

    #[test]
    fn glob_simple_question_matches() {
        assert!(glob_match("lib?", "lib1"));
        assert!(!glob_match("lib?", "libb_extra"));
    }

    #[test]
    fn glob_star_stops_at_a_slash_and_deep_star_does_not() {
        assert!(!glob_match("a*", "a/b"));
        assert!(!glob_match("a?b", "a/b"));
        assert!(glob_match("a*/b", "ax/b"));
        assert!(glob_match("**", "a/b/c"));
        assert!(glob_match("**/c", "a/b/c"));
        assert!(glob_match("a/**/c", "a/b/c"));
        assert!(glob_match("**c", "a/b/c"));
        assert!(!glob_match("**/d", "a/b/c"));
        assert!(glob_match("", ""));
        assert!(!glob_match("", "a"));
        assert!(glob_match("*", ""));
    }

    #[test]
    fn a_long_hostile_pattern_costs_no_stack() {
        assert!(!glob_match(&format!("{}x", "**".repeat(100_000)), "abc"));
        assert!(!glob_match(
            &format!("{}b", "*a".repeat(2047)),
            &"a".repeat(40)
        ));
    }

    #[test]
    fn glob_match_prefix_works() {
        assert!(glob_match_prefix("scratch", "scratch"));
        assert!(glob_match_prefix("scratch", "scratch/sub/dir"));
        assert!(!glob_match_prefix("scratch", "crates/scratch"));
    }

    #[test]
    fn a_long_pattern_is_refused_and_a_member_outside_is_named() {
        let ok = |m: &str, e: &str| check_patterns(&[m.into()], &[e.into()]).is_ok();
        assert!(ok("crates/*", "../scratch") && ok("../a", "x"));
        assert!(!ok("a", &"a".repeat(MAX_PATTERN_BYTES + 1)));
        assert!(!ok(&"a".repeat(MAX_PATTERN_BYTES + 1), "x"));

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("ws");
        for dir in ["ws/in", "lib"] {
            fs::create_dir_all(tmp.path().join(dir)).unwrap();
        }
        let dirs = ["in", "in/../in", "../lib", "../none"].map(|d| root.join(d));
        let found = outside(&root, &dirs).unwrap();
        assert_eq!(found, vec![&root.join("../lib")]);
    }

    #[test]
    fn normalize_path_removes_dotdot() {
        let p = PathBuf::from("/a/b/../c");
        assert_eq!(normalize_path(&p), PathBuf::from("/a/c"));
    }

    #[test]
    fn normalize_path_removes_curdot() {
        let p = PathBuf::from("/a/./b");
        assert_eq!(normalize_path(&p), PathBuf::from("/a/b"));
    }
}
