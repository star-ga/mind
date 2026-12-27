// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Version identity commit choice, included by `build.rs` and `tests/version_id_source.rs`.

/// Run `git` in `root`, no repository and no setting (`GIT_CONFIG*`) chosen by the
/// environment and no index file written by git (the build script watches `.git/index`);
/// `None` when it fails.
pub fn git_stdout(root: &std::path::Path, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new("git");
    for var in "GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR".split(' ') {
        cmd.env_remove(var);
    }
    for (var, _) in std::env::vars_os() {
        if var.to_string_lossy().starts_with("GIT_CONFIG") {
            cmd.env_remove(var);
        }
    }
    cmd.env("GIT_OPTIONAL_LOCKS", "0");
    let out = cmd.current_dir(root).args(args).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout).into_owned();
    out.status.success().then_some(text)
}

/// A full commit id: 40 lowercase hex digits.
pub fn is_commit_id(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// The commit to print, and whether git counts: only when `--show-prefix` printed an empty
/// line (the tree is the root of its own work tree) and HEAD is a full id. A copy inside
/// another repository (prefix `vendor/pkg/`) or with no git takes `env`, else `unknown`.
pub fn pick_commit(prefix: Option<&str>, head: Option<&str>, env: Option<&str>) -> (String, bool) {
    match (prefix.map(str::trim), head.map(str::trim)) {
        (Some(""), Some(h)) if is_commit_id(h) => (h.to_string(), true),
        _ => {
            let env = env.map(|s| s.trim().to_ascii_lowercase());
            let env = env.filter(|s| is_commit_id(s));
            (env.unwrap_or("unknown".into()), false)
        }
    }
}

/// The git metadata that can move `HEAD` or the dirty flag, in the form of
/// `cargo:rerun-if-changed`. The old text listed `.git/packed-refs` and the ref file of
/// `HEAD` with no check that they exist. Cargo takes a path that does not exist as changed
/// on every call, so a checkout with no `packed-refs` rebuilt the crate on each call. The
/// folder `reftable` is the ref store of a repository with that format: it has no ref files.
pub fn git_rerun_paths(root: &std::path::Path) -> Vec<String> {
    let git_path = |name: &str| {
        let p = git_stdout(root, &["rev-parse", "--git-path", name])?;
        Some(p.trim().to_string())
    };
    let mut paths: Vec<String> = ["HEAD", "index", "packed-refs", "reftable"]
        .iter()
        .filter_map(|name| git_path(name))
        .filter(|p| root.join(p).exists())
        .collect();
    // A branch whose ref lives only in `packed-refs` has no ref file. Creating that file
    // (`git commit`, `git update-ref`) changes its folder, so the nearest folder is watched.
    let head = git_stdout(root, &["symbolic-ref", "-q", "HEAD"]);
    if let Some(p) = head.and_then(|r| git_path(r.trim())) {
        let mut cur = std::path::Path::new(&p);
        while !root.join(cur).exists() {
            match cur.parent() {
                Some(up) if !up.as_os_str().is_empty() => cur = up,
                _ => return paths,
            }
        }
        paths.push(cur.to_string_lossy().into_owned());
    }
    paths
}

/// Whether a tracked file or the index differs from the commit; `true` when git fails.
/// An untracked file and a mode bit of the work tree are no input: cargo watches no path
/// and no time for them, so a flag that read them would go stale on the next call.
pub fn tracked_dirty(root: &std::path::Path) -> bool {
    let args = "-c core.fileMode=false status --porcelain --untracked-files=no";
    git_stdout(root, &args.split(' ').collect::<Vec<_>>()).is_none_or(|s| !s.trim().is_empty())
        || marked_file_differs(root)
}

/// `git status` skips a file whose index entry has the assume-unchanged or skip-worktree bit
/// (`ls-files -v` prints a lower-case letter or `S`), so the bytes of such a file are compared
/// here. A skip-worktree file that is not there is a sparse checkout, not a change.
fn marked_file_differs(root: &std::path::Path) -> bool {
    let Some(files) = git_stdout(root, &["ls-files", "-v", "-s", "-z"]) else {
        return true;
    };
    // One entry: `<letter> <mode> <id> <stage>\t<path>`.
    files.split('\0').any(|entry| {
        let marked = entry.starts_with(|c: char| c == 'S' || c.is_ascii_lowercase());
        let Some((head, path)) = entry.split_once('\t').filter(|_| marked) else {
            return false;
        };
        if entry.starts_with(['S', 's']) && !root.join(path).exists() {
            return false;
        }
        let now = git_stdout(root, &["hash-object", "--", path]);
        now.is_none_or(|id| head.split(' ').nth(2) != Some(id.trim()))
    })
}

/// The paths that `cargo:rerun-if-changed` takes for the tracked files. A file that exists
/// is watched itself. Cargo takes a path that does not exist as changed on every call, and
/// a file that comes back with its old time is not seen, so a removed tracked file is
/// watched by its nearest folder that exists (the root folder as `.`): a restore changes
/// that folder. The root folder holds `target`, so the crate is built on each call while
/// an entry of the root is removed.
pub fn tracked_rerun_paths(root: &std::path::Path) -> std::collections::BTreeSet<String> {
    let watch = |file: &str| {
        let mut cur = std::path::Path::new(file);
        while !root.join(cur).exists() {
            match cur.parent() {
                Some(up) => cur = up,
                None => break,
            }
        }
        let shown = cur.to_string_lossy().into_owned();
        if shown.is_empty() { ".".into() } else { shown }
    };
    let files = git_stdout(root, &["ls-files", "-z"]).unwrap_or_default();
    files
        .split('\0')
        .filter(|f| !f.is_empty())
        .map(watch)
        .collect()
}
