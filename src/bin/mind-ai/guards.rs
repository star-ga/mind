// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the MAP server takes from a peer before it keeps it or writes it back.

use super::{budget_error, defines};

/// Maximum number of MIC nodes a loaded module may contain. Bounds the work of
/// per-node validation/patch scans and the memory held by the resident module.
/// Exceeding this (on `load.mic` or after a `patch.*`) is `E103`.
pub(super) const MAX_MODULE_NODES: usize = 1_000_000;

/// Count the MIC nodes in `mic`.
pub(super) fn count_nodes(mic: &str) -> usize {
    mic.lines()
        .filter(|line| {
            let line = line.trim();
            line.starts_with('N') && !line.starts_with("N ")
        })
        .count()
}

/// Refuse a candidate module that has more nodes than the budget.
pub(super) fn module_nodes(seq: u64, mic: &str) -> Result<(), String> {
    let nodes = count_nodes(mic);
    if nodes <= MAX_MODULE_NODES {
        return Ok(());
    }
    let msg = format!("module too large: {nodes} nodes (max {MAX_MODULE_NODES})");
    Err(budget_error(seq, "E103", msg))
}

/// The largest module, in bytes, that a session holds. Exceeding this is `E105`.
pub(super) const MAX_MODULE_BYTES: usize = 64 * 1024 * 1024;

/// Refuse a module of `bytes` bytes. The caller asks before it builds the module.
pub(super) fn module_bytes(seq: u64, bytes: usize) -> Result<(), String> {
    if bytes <= MAX_MODULE_BYTES {
        return Ok(());
    }
    let msg = format!("module too large: {bytes} bytes (max {MAX_MODULE_BYTES})");
    Err(budget_error(seq, "E105", msg))
}

/// The size of `mic` after the one line that defines `target` gives way to `new`.
/// `None` when no line of `mic` defines it.
pub(super) fn replaced_bytes(
    seq: u64,
    mic: &str,
    target: &str,
    new: &str,
) -> Result<Option<usize>, String> {
    let mut old = mic.lines().filter(|line| defines(line, target));
    let Some(line) = old.next() else {
        return Ok(None);
    };
    let refused = |msg: &str| Err(format!("={seq} err msg=\"{msg}\""));
    if old.next().is_some() {
        return refused("more than one line of the module defines the target");
    }
    match new.lines().filter(|l| defines(l, target)).count() {
        0 => refused("missing node content"),
        1 => Ok(Some(mic.len() - line.len() + new.len())),
        _ => refused("more than one line for the target in the new text"),
    }
}

/// True when an answer may hold `word`: ASCII letters, digits, `_`, `.` and `-`, at
/// most 64 bytes. Such a word has no line end, no quote and no space.
pub(super) fn echoable(word: &str) -> bool {
    !word.is_empty()
        && word.len() <= 64
        && word
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

/// Refuse module text with a line that is the end mark of a heredoc: `dump`
/// writes the module in front of its own end mark.
pub(super) fn no_end_mark(seq: u64, text: &str) -> Result<(), String> {
    if text.split(['\n', '\r']).any(|line| line.trim() == "EOF") {
        return Err(format!(
            "={seq} err msg=\"the module text has an EOF line\""
        ));
    }
    Ok(())
}

/// True when each word of `words` is a mode of this server. Each mode holds in
/// every session: no command reads a file, opens a socket, starts a process or
/// runs code. Another word would promise what nothing here keeps.
pub(super) fn known_modes(words: &str) -> bool {
    words
        .split(',')
        .all(|w| matches!(w.trim(), "" | "no_io" | "no_unsafe" | "pure_only"))
}
