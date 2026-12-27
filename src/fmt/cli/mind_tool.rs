// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `mindc fmt` on the formatter that is written in MIND (tools/fmt, docs/mind-tools.md).
//!
//! On x86-64 Linux the MIND formatter does the whole command. The formatter in Rust runs on the
//! other systems, and with `MINDC_MIND_TOOLS=compare` beside the one in MIND.

#[cfg(feature = "std-surface")]
use crate::build::native_bridge::tool::{FMT, NoAnswer};
#[cfg(feature = "std-surface")]
use crate::fmt::replace::read_source;
use crate::lint::mind_twin::compare_mode;
use crate::project::MindcraftFormatConfig;
#[cfg(feature = "std-surface")]
use std::ffi::OsString;

/// Run the MIND formatter: the exit status of the command, or `None` when the formatter in Rust
/// has to run. It does the whole run, so its output is one piece. Two cases:
///
/// - The tool did not start or did not come to its end, and one line on stderr says why. A file
///   that the tool wrote stays as it is, because a second format changes nothing. When the user
///   stopped the tool, the command ends.
/// - With no word: a source has one of the two valid forms that the parser in MIND does not read
///   yet (`unread`, `value_below`).
// deferred: goes away when tools/front reads the text as this parser does (`parse_source`).
pub(super) fn run(
    paths: &[String],
    flags: [bool; 4],
    cfg: &MindcraftFormatConfig,
    stdin: Option<&[u8]>,
) -> Option<i32> {
    start(paths, flags, cfg, stdin).unwrap_or_else(|why| {
        eprintln!("error[fmt]: {why}");
        Some(1)
    })
}

#[cfg(feature = "std-surface")]
fn start(
    paths: &[String],
    flags: [bool; 4],
    cfg: &MindcraftFormatConfig,
    stdin: Option<&[u8]>,
) -> Result<Option<i32>, String> {
    use crate::project::toolchain_pin::native_host_gate;
    use std::env::consts::{ARCH, OS};
    if compare_mode()? || native_host_gate(ARCH, OS, false).is_some() {
        return Ok(None);
    }
    if match stdin {
        Some(text) => std::str::from_utf8(text).is_ok_and(|src| unread(src, cfg)),
        None => super::resolve_paths(paths).is_ok_and(|files| any_unread(&files, cfg)),
    } {
        return Ok(None);
    }
    let mut args = vec![width(cfg)];
    let names = ["--check", "--diff", "--stdin", "--fix"];
    let given = std::iter::zip(names, flags).filter(|(_, is_set)| *is_set);
    args.extend(given.map(|(name, _)| name.into()));
    // The paths go to the tool on stdin: its own list of arguments has the limit that `mindc`
    // already met. With `--stdin` there are no paths, and the tool gets the text that `mindc` read.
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
    }
    match FMT.command(&args, stdin.unwrap_or(&names)) {
        Ok(code) => Ok(Some(code)),
        Err(NoAnswer { why, is_stopped }) if is_stopped => Err(format!(
            "{why}. Files that it did not reach are not done. A file holds its old text or its new \
             text in full, or its complete new text is in the file `.NAME.fmt-keep` beside it"
        )),
        Err(NoAnswer { why, .. }) => {
            eprintln!("warning[fmt]: {why}. The formatter in Rust does the whole run");
            Ok(None)
        }
    }
}

/// The error for a file with the new text of a write that did not end beside it
/// (tools/fmt/fmt_command.mind has the same words). The file itself can be cut, so the formatter
/// in Rust does not touch it either.
pub(super) fn check_kept(path: &std::path::Path) -> Result<(), String> {
    let target = std::fs::read_link(path).and_then(|_| std::fs::canonicalize(path));
    let target = target.unwrap_or_else(|_| path.to_path_buf());
    let mut name = std::ffi::OsString::from(".");
    name.push(target.file_name().unwrap_or_default());
    name.push(".fmt-keep");
    let kept = target.with_file_name(name);
    if std::fs::symlink_metadata(&kept).is_err() {
        return Ok(());
    }
    Err(format!(
        "a write of this file did not end. Compare the file with {}: one of them has the text in \
         full. Move it over the file or remove it",
        kept.display()
    ))
}

#[cfg(feature = "std-surface")]
fn push_name(names: &mut Vec<u8>, path: &std::ffi::OsStr) {
    names.extend_from_slice(path.as_encoded_bytes());
    names.push(0);
}

/// A build of `mindc` with no tool image.
#[cfg(not(feature = "std-surface"))]
fn start(
    _: &[String],
    _: [bool; 4],
    _: &MindcraftFormatConfig,
    _: Option<&[u8]>,
) -> Result<Option<i32>, String> {
    compare_mode().map(|_| None)
}

/// Why the formatter that `mindc fmt` runs here refuses `src`, when that is the one in MIND and it
/// does. `None` also when the tool gives no answer: `mindc fmt` then names the reason itself.
pub(crate) fn refusal(src: &str, cfg: &MindcraftFormatConfig) -> Option<String> {
    tool_refusal(src, cfg).filter(|why| !is_unread(src, why, cfg))
}

/// The words of the tool for the form that it does not read yet (tools/fmt/fmt_unsure.mind).
const UNREAD: &str = "`invariant` before a name and `{` opens a block; it is none here";

/// Does only the formatter in MIND refuse `src`, for the form that it does not read yet? Or would
/// it take the value of a `return` for a statement of its own?
#[cfg(feature = "std-surface")]
fn unread(src: &str, cfg: &MindcraftFormatConfig) -> bool {
    value_below(src)
        || src.contains("invariant")
            && tool_refusal(src, cfg).is_some_and(|why| is_unread(src, &why, cfg))
}

/// Does a `return` of `src` have a word behind the end of its line? The parser in Rust can take it
/// for the value (`parser::line_forms`). The parser in MIND never does, and says nothing.
#[cfg(feature = "std-surface")]
fn value_below(src: &str) -> bool {
    let ends_a_line = |rest: &str| {
        let rest = rest.trim_start_matches([' ', '\t', '\r']);
        rest.starts_with(['\n', '/'])
    };
    // Most files have no such line, and then their comments are not looked for.
    if !src.split("return").skip(1).any(ends_a_line) {
        return false;
    }
    let code = crate::parser::blank_comments(src);
    code.match_indices("return").any(|(at, word)| {
        let rest = &code[at + word.len()..];
        let next = rest.trim_start();
        let gap = &rest[..rest.len() - next.len()];
        gap.contains('\n') && !next.is_empty() && !next.starts_with(['}', ';'])
    })
}

/// The same question for files. One start of the tool answers for 100 of them: a start for each
/// file took most of the time of a run. A path that cannot be read is left to the tool.
#[cfg(feature = "std-surface")]
fn any_unread(files: &[std::path::PathBuf], cfg: &MindcraftFormatConfig) -> bool {
    let read = |path: &std::path::PathBuf| read_source(path).unwrap_or_default();
    let mut with_word = Vec::new();
    for path in files {
        let src = read(path);
        if value_below(&src) {
            return true;
        }
        if src.contains("invariant") {
            with_word.push(path);
        }
    }
    let args = [width(cfg), "--check".into(), "--names-stdin".into()];
    with_word.chunks(100).any(|part| {
        let mut names = Vec::new();
        part.iter()
            .for_each(|path| push_name(&mut names, path.as_os_str()));
        let answer = FMT.filter(&args, &names);
        // A long text comes with a gap in its middle.
        answer.is_ok_and(|(_, _, why)| {
            why.len() >= 16 << 10 || String::from_utf8_lossy(&why).contains(UNREAD)
        }) && part.iter().any(|path| unread(&read(path), cfg))
    })
}

fn is_unread(src: &str, why: &str, cfg: &MindcraftFormatConfig) -> bool {
    why.contains(UNREAD) && crate::fmt::format_source(src, cfg).is_ok()
}

fn tool_refusal(src: &str, cfg: &MindcraftFormatConfig) -> Option<String> {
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
