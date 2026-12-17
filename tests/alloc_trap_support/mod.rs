// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).
//! Shared by `alloc_trap_line.rs` and `alloc_trap_win.rs`: where the runtime C
//! lives and the "first hit is code" check of every header mutant.
use std::path::PathBuf;
pub fn runtime_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime-support")
}
/// The text of one file of `runtime-support/`.
pub fn read_runtime(file: &str) -> String {
    std::fs::read_to_string(runtime_dir().join(file)).expect("read runtime-support file")
}
/// The 1-based line of the FIRST hit of `pat` in `src`, or why it is not code.
/// A first hit in a comment (a line that starts with `//`, `/*` or `*`, or text
/// after `//` on a code line) is an error: a mutant that edits it changes no code.
pub fn first_hit_is_code(src: &str, pat: &str) -> Result<usize, String> {
    let at = src.find(pat).ok_or(format!("`{pat}` not found"))?;
    let line_no = src[..at].matches('\n').count() + 1;
    let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
    let line = src[line_start..].lines().next().unwrap_or("").trim();
    let before = &src[line_start..at];
    let in_comment = ["//", "/*", "*"].iter().any(|c| line.starts_with(c)) || before.contains("//");
    if in_comment {
        return Err(format!(
            "first hit of `{pat}` is a comment, line {line_no}: {line}"
        ));
    }
    Ok(line_no)
}
