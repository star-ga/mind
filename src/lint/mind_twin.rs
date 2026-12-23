// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The comparison of a lint rule in MIND with its Rust twin (docs/mind-tools.md).

use std::path::Path;

#[cfg(feature = "std-surface")]
use super::rules::trailing_whitespace::findings;
#[cfg(feature = "std-surface")]
use crate::build::native_bridge::tool::{TRAILING_WHITESPACE, Tool, push};

/// `MINDC_MIND_TOOLS`: `compare` is `true`, no variable is `false`, each other value is an error.
pub fn compare_mode() -> Result<bool, String> {
    match std::env::var_os("MINDC_MIND_TOOLS") {
        None => Ok(false),
        #[cfg(feature = "std-surface")]
        Some(mode) if mode == "compare" => Ok(true),
        Some(mode) => Err(format!(
            "MINDC_MIND_TOOLS={mode:?} is not known here, no file is checked"
        )),
    }
}

/// In compare mode with `lint` set, a difference between the MIND tool and the Rust rule on
/// `sources`, or a tool that did not run, is an error.
#[cfg_attr(not(feature = "std-surface"), allow(unused_variables))]
pub fn agree(sources: &[(impl AsRef<Path>, impl AsRef<str>)], lint: bool) -> Result<(), String> {
    #[cfg(feature = "std-surface")]
    if lint && compare_mode()? {
        return compare(&TRAILING_WHITESPACE, sources);
    }
    Ok(())
}

/// Run `tool` on `sources` and require the findings of the Rust rule, byte for byte.
#[cfg(feature = "std-surface")]
pub fn compare(
    tool: &Tool<'_>,
    sources: &[(impl AsRef<Path>, impl AsRef<str>)],
) -> Result<(), String> {
    let (mut rust, mut files) = (Vec::new(), Vec::new());
    for (i, (path, source)) in sources.iter().enumerate() {
        let (path, source) = (path.as_ref(), source.as_ref());
        files.push((path.as_os_str().as_encoded_bytes(), source.as_bytes()));
        for d in findings(source, path) {
            let mut finding = Vec::new();
            for number in [i, d.span.start, d.span.end] {
                push(&mut finding, &(number as u64).to_le_bytes());
            }
            let (help, fix) = (d.help, d.auto_fix.map(|f| f.replacement));
            for text in [
                d.rule_id,
                d.message,
                help.unwrap_or_default(),
                fix.unwrap_or_default(),
            ] {
                push(&mut finding, text.as_bytes());
            }
            push(&mut rust, &finding);
        }
    }
    let mind = tool.run(&[], &files)?;
    if mind.status == 0 && mind.body == rust {
        return Ok(());
    }
    let same = std::iter::zip(&mind.body, &rust).take_while(|(m, r)| m == r);
    Err(format!(
        "the MIND tool `{}` differs from its Rust rule: status {}, {} bytes against {}, equal up to byte {}",
        tool.file,
        mind.status,
        mind.body.len(),
        rust.len(),
        same.count()
    ))
}
