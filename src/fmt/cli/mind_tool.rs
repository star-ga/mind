// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` on the formatter that is written in MIND (tools/fmt, docs/mind-tools.md).
//!
//! On x86-64 Linux the MIND formatter does the whole command. The formatter in Rust runs on the
//! other systems, and with `MINDC_MIND_TOOLS=compare` beside the one in MIND.

#[cfg(feature = "std-surface")]
use crate::build::native_bridge::tool::FMT;
use crate::lint::mind_twin::compare_mode;
use crate::project::MindcraftFormatConfig;
#[cfg(feature = "std-surface")]
use std::ffi::OsString;

/// Run the MIND formatter: the exit status of the command, or `None` when the formatter in Rust
/// has to run. A tool that does not start or does not end is an error, never a change to Rust.
pub(super) fn run(paths: &[String], flags: [bool; 4], cfg: &MindcraftFormatConfig) -> Option<i32> {
    start(paths, flags, cfg).unwrap_or_else(|why| {
        eprintln!("error[fmt]: {why}");
        Some(1)
    })
}

#[cfg(feature = "std-surface")]
fn start(
    paths: &[String],
    flags: [bool; 4],
    cfg: &MindcraftFormatConfig,
) -> Result<Option<i32>, String> {
    use crate::project::toolchain_pin::native_host_gate;
    use std::env::consts::{ARCH, OS};
    if compare_mode()? || native_host_gate(ARCH, OS, false).is_some() {
        return Ok(None);
    }
    let mut args = vec![width(cfg)];
    let names = ["--check", "--diff", "--stdin", "--fix"];
    let given = std::iter::zip(names, flags).filter(|(_, is_set)| *is_set);
    args.extend(given.map(|(name, _)| name.into()));
    // The paths go to the tool on stdin: its own list of arguments has the limit that `mindc`
    // already met. With `--stdin` there are no paths, and the tool reads the stdin of `mindc`.
    let mut names = Vec::new();
    if !flags[2] {
        args.push("--names-stdin".into());
        for path in paths {
            push_name(&mut names, path.as_ref());
        }
        if paths.is_empty() {
            // The tool has no call for the path of the current folder when a folder above is closed.
            let here = std::env::current_dir();
            let here = here.map_err(|e| format!("cannot read current directory: {e}"))?;
            push_name(&mut names, here.as_os_str());
        }
    } else {
        args.push("--".into());
        args.extend(paths.iter().map(OsString::from));
    }
    FMT.command(&args, (!flags[2]).then_some(&names[..]))
        .map(Some)
}

#[cfg(feature = "std-surface")]
fn push_name(names: &mut Vec<u8>, path: &std::ffi::OsStr) {
    names.extend_from_slice(path.as_encoded_bytes());
    names.push(0);
}

/// A build of `mindc` with no tool image.
#[cfg(not(feature = "std-surface"))]
fn start(_: &[String], _: [bool; 4], _: &MindcraftFormatConfig) -> Result<Option<i32>, String> {
    compare_mode().map(|_| None)
}

/// Why the formatter that `mindc fmt` runs here refuses `src`, when that is the one in MIND and it
/// does. `None` also when the tool gives no answer: `mindc fmt` then names the reason itself.
pub(crate) fn refusal(src: &str, cfg: &MindcraftFormatConfig) -> Option<String> {
    #[cfg(feature = "std-surface")]
    {
        let args = [width(cfg), "--stdin".into()];
        if let Ok((1, _, why)) = FMT.filter(&args, src.as_bytes()) {
            let why = String::from_utf8_lossy(&why);
            return Some(
                why.trim_end()
                    .trim_start_matches("error[fmt]: ")
                    .to_string(),
            );
        }
    }
    let _ = (src, cfg);
    None
}

/// The indent width, so that both formatters and `mindc check` read `Mind.toml` by one rule.
#[cfg(feature = "std-surface")]
fn width(cfg: &MindcraftFormatConfig) -> OsString {
    format!("--indent_width={}", cfg.indent_width).into()
}

/// The formatter in Rust. In compare mode the MIND formatter gets the same text, and another
/// answer, or none, is an error.
pub(super) fn format_source(src: &str, cfg: &MindcraftFormatConfig) -> Result<String, String> {
    let rust = crate::fmt::format_source(src, cfg).map_err(|e| e.to_string());
    #[cfg(feature = "std-surface")]
    if compare_mode()? {
        agree(src, cfg, &rust)?;
    }
    rust
}

#[cfg(feature = "std-surface")]
fn agree(
    src: &str,
    cfg: &MindcraftFormatConfig,
    rust: &Result<String, String>,
) -> Result<(), String> {
    let (code, text, error) = FMT.filter(&[width(cfg), "--stdin".into()], src.as_bytes())?;
    let want = match rust {
        Ok(text) => (0, text.clone(), String::new()),
        Err(why) => (1, String::new(), format!("error[fmt]: {why}\n")),
    };
    if code == want.0 && text == want.1.as_bytes() && error == want.2.as_bytes() {
        return Ok(());
    }
    let same = std::iter::zip(&text, want.1.as_bytes()).take_while(|(m, r)| m == r);
    Err(format!(
        "the MIND tool `{}` differs from the formatter in Rust: status {code} against {}, {} bytes \
         against {}, equal up to byte {}; {}",
        FMT.file,
        want.0,
        text.len(),
        want.1.len(),
        same.count(),
        String::from_utf8_lossy(&error).trim_end()
    ))
}
