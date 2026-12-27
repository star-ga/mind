// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What `check`, `verify` and `lint` answer about the module of a session: the
//! mic@1 reader and the IR verifier of the compiler, and one rule of lint.

use std::collections::HashSet;

use libmind::ir::compact::parse_mic;
use libmind::ir::verify_module;

/// `check` and `verify`: the first thing that the reader or the verifier refuses.
pub(super) fn check(seq: u64, mic: &str) -> String {
    let found = match parse_mic(mic) {
        Ok(module) => verify_module(&module)
            .err()
            .map(|e| format!("E:module:{}", shown(&e.to_string()))),
        Err(e) => Some(format!("E:line {}:{}", e.line, shown(&e.message))),
    };
    answer(seq, "diags", found.into_iter().collect())
}

/// `lint`: one hint for each node that no line names. A module that the reader
/// refuses gets no count.
pub(super) fn lint(seq: u64, mic: &str) -> String {
    if parse_mic(mic).is_err() {
        return format!("={seq} err msg=\"the module does not pass check\"");
    }
    answer(seq, "hints", unused_nodes(mic))
}

fn answer(seq: u64, key: &str, lines: Vec<String>) -> String {
    if lines.is_empty() {
        return format!("={seq} ok {key}=0");
    }
    let count = lines.len();
    format!("={seq} ok {key}={count} <<EOF\n{}\nEOF", lines.join("\n"))
}

/// A message of the reader or of the verifier, which can quote the module, as one
/// short line.
fn shown(message: &str) -> String {
    let one_line = |c: char| if c.is_control() { ' ' } else { c };
    message.chars().take(200).map(one_line).collect()
}

/// The nodes that no line names, in a module that the reader accepted.
fn unused_nodes(mic: &str) -> Vec<String> {
    let used: HashSet<usize> = mic
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .flat_map(|line| line.split_whitespace().skip(1))
        .filter_map(|word| word.strip_prefix('N')?.parse().ok())
        .collect();
    let unused = |(at, line): (usize, &str)| {
        let rest = line.trim().strip_prefix('N')?;
        let id: usize = rest.split_whitespace().next()?.parse().ok()?;
        (!used.contains(&id)).then(|| format!("H:line {}:node N{id} has no use", at + 1))
    };
    mic.lines().enumerate().filter_map(unused).collect()
}
