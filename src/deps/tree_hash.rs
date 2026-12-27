// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Canonical SHA-256 of a dependency directory tree (moved out of `deps/mod.rs`). The walk
//! follows a link to a folder of the same tree and refuses one that leads outside of it. The
//! folders reached through links are capped, so loops such as `a -> .` cannot keep the walk
//! alive. Only each file's digest is kept, and the file count is capped.
//! MIND replacement: the RFC 0008 pure-MIND dependency orchestrator.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};

/// One file of a tree: its path relative to the root (`/` separators) and its SHA-256.
pub(super) type TreeFile = (String, String);

/// Left out of every tree hash, at any depth. A file below one can change with no drift, so an
/// entry there gets a warning (`project::path_deps`).
pub(crate) const NEVER_HASHED: [&str; 2] = [".git", ".mind_tree_sha256"];

/// Most files one dependency tree may hold; a larger tree is refused, not hashed.
const MAX_TREE_FILES: usize = 200_000;

/// Most links in the path of one entry; an entry behind more of them is skipped. Linux follows 40
/// in one path, so a tree with one loop has the hash that 0.10.6 gives it there. The walk counts
/// them itself, because the count of the system depends on the path of the tree and on its load.
const MAX_LINKS_IN_PATH: usize = 40;
/// Most folders the walk enters through directory links: several loops multiply.
const MAX_LINKED_DIRS: usize = 20_000;

/// One walk: the resolved root, the paths below it that are left out, the folders entered through
/// links, and each file with its digest.
struct Walk<'a> {
    root: PathBuf,
    left_out: &'a [String],
    linked_dirs: usize,
    files: Vec<TreeFile>,
}

/// Compute a canonical SHA-256 of a directory tree.
///
/// Algorithm:
///   1. Walk the tree in sorted order (by relative POSIX path).
///   2. Skip `.git/` and `.mind_tree_sha256`.
///   3. For each file: `file_sha256 = SHA256(file_bytes)`.
///   4. Accumulate `"<rel_path>\0<file_sha256_hex>\0"` into outer hasher.
///   5. Return lower-hex of the outer digest.
///
/// The lock of a path dependency leaves out the build output too (`guard::path_dep_tree`).
pub fn compute_tree_sha256(dir: &Path) -> Result<String> {
    Ok(tree_hash(&tree_files(dir, &[])?))
}

/// The files of the tree at `dir` in path order, without the paths `left_out` (relative to `dir`,
/// with `/` separators).
pub(super) fn tree_files(dir: &Path, left_out: &[String]) -> Result<Vec<TreeFile>> {
    let root = dir.canonicalize();
    let root = root.with_context(|| format!("read dir {}", dir.display()))?;
    let mut walk = Walk {
        root: root.clone(),
        left_out,
        linked_dirs: 0,
        files: Vec::new(),
    };
    collect_files("", &root, 0, &mut walk)?;
    let mut files = walk.files;
    files.sort_by(|a, b| a.0.cmp(&b.0)); // stable: two names can be one text
    Ok(files)
}

pub(super) fn tree_hash<'a>(files: impl IntoIterator<Item = &'a TreeFile>) -> String {
    let mut outer_data: Vec<u8> = Vec::new();
    for (rel, file_hash) in files {
        outer_data.extend_from_slice(rel.as_bytes());
        outer_data.push(b'\0');
        outer_data.extend_from_slice(file_hash.as_bytes());
        outer_data.push(b'\0');
    }
    sha256_bytes(&outer_data)
}

/// Collect the folder `dir`, a path with no link in it, which stands at `rel` in the tree (empty
/// for the root, else with a `/` at its end) behind `links` links.
fn collect_files(rel: &str, dir: &Path, links: usize, walk: &mut Walk<'_>) -> Result<()> {
    walk.linked_dirs += usize::from(links > 0);
    if walk.linked_dirs > MAX_LINKED_DIRS {
        return Err(anyhow!(
            "the directory links of the dependency tree lead through more than \
             {MAX_LINKED_DIRS} folders"
        ));
    }
    let read = match fs::read_dir(dir) {
        Ok(read) => read,
        // An unreadable sub-folder (a root-owned `/tmp/systemd-private-*` sibling) is never
        // part of the MIND module tree: skip it and keep `mindc` usable from any folder.
        Err(e) if !rel.is_empty() => {
            eprintln!("mindc: skipping unreadable dir {}: {e}", dir.display());
            return Ok(());
        }
        Err(e) => return Err(e).with_context(|| format!("read dir {}", dir.display())),
    };
    let mut entries: Vec<_> = read.flatten().collect();
    entries.sort_by_key(|e| e.file_name());

    for entry in entries {
        let path = entry.path();
        let name = entry.file_name();
        // Before the link rule: a name that is left out is not walked, so nothing of it is read.
        let shown = name.to_string_lossy();
        if NEVER_HASHED.contains(&&*shown) {
            continue;
        }
        let rel = format!("{rel}{}", shown.replace('\\', "/"));
        if walk.left_out.contains(&rel) {
            continue;
        }
        let ft = entry.file_type()?; // does not follow a link
        let (real, links) = if ft.is_symlink() {
            match path.canonicalize() {
                Ok(real) if links < MAX_LINKS_IN_PATH => (real, links + 1),
                _ => continue, // a dangling link, or one link too many
            }
        } else {
            (path, links)
        };
        if real.is_dir() {
            if !real.starts_with(&walk.root) {
                return Err(anyhow!(
                    "refusing directory link in dependency tree: {rel} leads outside of the \
                     dependency"
                ));
            }
            collect_files(&format!("{rel}/"), &real, links, walk)?;
        } else if real.is_file() {
            // A link to a file keeps its old meaning: the bytes it names.
            if walk.files.len() >= MAX_TREE_FILES {
                return Err(anyhow!(
                    "dependency tree holds more than {MAX_TREE_FILES} files"
                ));
            }
            let bytes = fs::read(&real).with_context(|| format!("read {}", real.display()))?;
            walk.files.push((rel, sha256_bytes(&bytes)));
        }
    }
    Ok(())
}

/// SHA-256 of raw bytes, returned as a lower-hex string.
fn sha256_bytes(data: &[u8]) -> String {
    super::mini_sha256(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}
