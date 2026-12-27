// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Whether `Mind.lock` still states what `Mind.toml` asks for (moved out of `deps/mod.rs`).
//! Reads no tree and no network. MIND place: `mo_lock_names` of `tools/modules/mo_lock.mind`.

use std::collections::BTreeSet;

use super::{DepError, DepKind, LockEntry, MindLock, address};

/// A full commit id, which names one commit with no look at the repository.
fn is_full_id(rev: &str) -> bool {
    matches!(rev.len(), 40 | 64) && rev.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The name that `Mind.toml` asks a repository for, as the lock records it. `None` for a
/// full commit id: the `rev` of the entry pins that one.
pub(super) fn requested_name(
    rev: Option<&str>,
    tag: Option<&str>,
    branch: Option<&str>,
) -> Option<String> {
    let named = |kind: &str, name: &str| format!("{kind}:{name}");
    match rev {
        Some(rev) if is_full_id(rev) => None,
        Some(rev) => Some(named("rev", rev)),
        None => tag
            .map(|t| named("tag", t))
            .or_else(|| branch.map(|b| named("branch", b))),
    }
}

/// The commit of a git entry is the one that the manifest asks for.
fn check_git_ref(
    entry: &LockEntry,
    rev: Option<&str>,
    tag: Option<&str>,
    branch: Option<&str>,
) -> Result<(), DepError> {
    let stale = |locked: &str, asked: &str| {
        Err(DepError::LockStale(format!(
            "Mind.lock entry for '{}' is locked at '{locked}' but Mind.toml asks for '{asked}'. \
             Run 'mindc lock' to update.",
            entry.name
        )))
    };
    let Some(asked) = requested_name(rev, tag, branch) else {
        let rev = rev.unwrap_or_default();
        return if entry.rev.eq_ignore_ascii_case(rev) {
            Ok(())
        } else {
            stale(&entry.rev, rev)
        };
    };
    match &entry.requested {
        Some(locked) if *locked == asked => Ok(()),
        Some(locked) => stale(locked, &asked),
        // A lock of an older release has no name to compare; it stays valid.
        None => {
            eprintln!(
                "note: Mind.lock does not record which name gave the commit of '{}' \
                 (Mind.toml asks for '{asked}'): run 'mindc lock' to record it",
                entry.name
            );
            Ok(())
        }
    }
}

/// Equal entries for `mindc lock --check`. A lock of an older release records no requested
/// name, and that alone is no difference.
pub(super) fn same_entries(existing: &[LockEntry], new: &[LockEntry]) -> bool {
    existing.len() == new.len()
        && existing.iter().zip(new).all(|(old, new)| {
            let requested = old.requested.as_ref().and(new.requested.clone());
            *old == LockEntry {
                requested,
                ..new.clone()
            }
        })
}

/// `Mind.lock` names the dependencies of `Mind.toml`, each with its source and its commit.
pub(super) fn check_lockfile_staleness(
    relevant: &[(String, DepKind)],
    lock: &MindLock,
) -> Result<(), DepError> {
    let lock_names: BTreeSet<&str> = lock.dependencies.iter().map(|e| e.name.as_str()).collect();
    let manifest_names: BTreeSet<&str> = relevant.iter().map(|(n, _)| n.as_str()).collect();

    let missing: Vec<&str> = manifest_names
        .iter()
        .copied()
        .filter(|n| !lock_names.contains(n))
        .collect();
    let extra: Vec<&str> = lock_names
        .iter()
        .copied()
        .filter(|n| !manifest_names.contains(n))
        .collect();

    if !missing.is_empty() || !extra.is_empty() {
        let mut msg = "Mind.lock is stale relative to Mind.toml.".to_string();
        if !missing.is_empty() {
            msg.push_str(&format!(
                "\n  Missing from Mind.lock: {}",
                missing.join(", ")
            ));
        }
        if !extra.is_empty() {
            msg.push_str(&format!(
                "\n  Extra in Mind.lock (not in manifest): {}",
                extra.join(", ")
            ));
        }
        msg.push_str("\nRun 'mindc lock' to update.");
        return Err(DepError::LockStale(msg));
    }

    for (name, kind) in relevant {
        if let Some(entry) = lock.dependencies.iter().find(|e| &e.name == name) {
            let expected = match kind {
                DepKind::Path(path) => format!("path:{path}"),
                DepKind::Git { url, .. } => format!("git+{url}"),
            };
            if entry.source != expected {
                return Err(DepError::LockStale(format!(
                    "Mind.lock entry for '{}' has source '{}' but Mind.toml names '{}'. \
                     Run 'mindc lock' to update.",
                    name,
                    address::hide(&entry.source, &entry.source),
                    address::hide(&expected, &expected)
                )));
            }
            if let DepKind::Git {
                rev, tag, branch, ..
            } = kind
            {
                check_git_ref(entry, rev.as_deref(), tag.as_deref(), branch.as_deref())?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "https://example.invalid/remote.git";

    fn entry(rev: &str, requested: Option<&str>) -> LockEntry {
        LockEntry {
            name: "remote".into(),
            source: format!("git+{URL}"),
            rev: rev.into(),
            requested: requested.map(str::to_owned),
            tree_sha256: String::new(),
        }
    }

    fn check(kind: [Option<&str>; 3], locked: LockEntry) -> Result<(), DepError> {
        let [rev, tag, branch] = kind.map(|part| part.map(str::to_owned));
        let url = URL.to_string();
        let git = DepKind::Git {
            url,
            rev,
            tag,
            branch,
        };
        let lock = MindLock {
            schema_version: 1,
            dependencies: vec![locked],
        };
        check_lockfile_staleness(&[("remote".to_string(), git)], &lock)
    }

    #[test]
    fn a_full_commit_id_of_the_manifest_is_the_one_of_the_lock() {
        let (a, b) = ("a".repeat(40), "b".repeat(40));
        check([Some(&a), None, None], entry(&a, None)).unwrap();
        check([Some(&a.to_uppercase()), None, None], entry(&a, None)).unwrap();
        let err = check([Some(&a), None, None], entry(&b, None)).unwrap_err();
        assert!(matches!(err, DepError::LockStale(_)), "{err}");
        let text = err.to_string();
        assert!(text.contains(&a) && text.contains(&b), "{text}");
    }

    #[test]
    fn a_tag_a_branch_or_a_short_rev_is_the_recorded_name() {
        let c = "c".repeat(40);
        let asks = [
            ([Some("abc1234"), None, None], "rev:abc1234"),
            ([None, Some("v1"), None], "tag:v1"),
            ([None, None, Some("v1")], "branch:v1"),
        ];
        for (kind, name) in asks {
            check(kind, entry(&c, Some(name))).unwrap();
            // A lock of an older release records no name.
            check(kind, entry(&c, None)).unwrap();
            let err = check(kind, entry(&c, Some("tag:v0"))).unwrap_err();
            assert!(matches!(err, DepError::LockStale(_)), "{err}");
            assert!(err.to_string().contains(name), "{err}");
        }
    }

    #[test]
    fn a_lock_with_no_recorded_name_equals_a_new_one_and_keeps_its_text() {
        let c = "c".repeat(40);
        let (old, new) = (entry(&c, None), entry(&c, Some("tag:v1")));
        assert!(same_entries(
            std::slice::from_ref(&old),
            std::slice::from_ref(&new)
        ));
        let other = entry(&c, Some("tag:v2"));
        assert!(!same_entries(&[other], std::slice::from_ref(&new)));
        assert!(!same_entries(&[], &[new]));
        assert!(!toml::to_string(&old).unwrap().contains("requested"));
    }
}
