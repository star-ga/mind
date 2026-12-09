// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Version identity commit choice, included by `build.rs` and `tests/version_id_source.rs`.

/// Run `git` in `root`, no repository chosen by the environment; `None` when it fails.
pub fn git_stdout(root: &std::path::Path, args: &[&str]) -> Option<String> {
    let mut cmd = std::process::Command::new("git");
    for var in "GIT_DIR GIT_WORK_TREE GIT_INDEX_FILE GIT_COMMON_DIR".split(' ') {
        cmd.env_remove(var);
    }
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
