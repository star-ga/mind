// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! `mindc fmt` subcommand dispatcher.
//!
//! Handles path resolution, config loading, and the three output modes:
//! - Default: format files in-place via atomic rename.
//! - `--check`: exit 1 if any file would change; no write.
//! - `--diff`: print unified diff to stdout; no write.
//! - `--stdin`: read from stdin, write to stdout.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

pub use crate::fmt::diff::{print_unified_diff, unified_diff_str};
use crate::fmt::replace::{open_regular, read_source, replace_source};
use crate::project::{MindcraftFormatConfig, governing_project_root, load_manifest};

pub(crate) mod mind_tool;
use mind_tool::format_source;

/// Entry point called from `mindc.rs`.
///
/// Returns an exit code: 0 = clean, 1 = drift/error, 2 = usage error.
///
/// The `fix` flag is an explicit alias for the default write mode: files are
/// formatted in-place and a summary line `Formatted N files, M unchanged` is
/// printed to stdout.
pub fn run_fmt(paths: &[String], check: bool, diff: bool, stdin: bool, fix: bool) -> i32 {
    // --stdin is mutually exclusive with positional paths.
    if stdin && !paths.is_empty() {
        eprintln!("error[fmt]: --stdin cannot be combined with positional paths");
        return 2;
    }

    let cfg = match load_fmt_config() {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("error[fmt]: {e}");
            return 1;
        }
    };

    let mut text = Vec::new();
    if stdin {
        if let Err(e) = io::stdin().read_to_end(&mut text) {
            eprintln!("error[fmt]: failed to read stdin: {e}");
            return 1;
        }
    }

    // x86-64 Linux stops here: the formatter written in MIND does the whole command. When it
    // cannot, the code below does.
    let given = stdin.then_some(&text[..]);
    if let Some(code) = mind_tool::run(paths, [check, diff, stdin, fix], &cfg, given) {
        return code;
    }

    if stdin {
        return run_stdin_mode(text, &cfg);
    }

    let files = match resolve_paths(paths) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("error[fmt]: {e}");
            return 1;
        }
    };

    if files.is_empty() {
        if fix {
            println!("Formatted 0 files, 0 unchanged.");
        }
        return 0;
    }

    let mut exit_code = 0_i32;
    let mut formatted_count = 0usize;
    let mut unchanged_count = 0usize;

    for path in &files {
        match process_file(path, check, diff, &cfg) {
            Ok(FileResult::Clean) => {
                unchanged_count += 1;
            }
            Ok(FileResult::Written) => {
                formatted_count += 1;
            }
            Ok(FileResult::Drifted) => {
                exit_code = 1;
            }
            Err(e) => {
                eprintln!("error[fmt]: {}: {e}", path.display());
                exit_code = 1;
            }
        }
    }

    if fix {
        println!(
            "Formatted {formatted_count} file{}, {unchanged_count} unchanged.",
            if formatted_count == 1 { "" } else { "s" },
        );
    }

    exit_code
}

/// The options of the `Mind.toml` that governs the current directory, or the defaults. One that
/// cannot be read is an error, and so is an option out of its range: with another indent width each
/// file would change.
fn load_fmt_config() -> Result<MindcraftFormatConfig, String> {
    let Ok(root) = governing_project_root() else {
        return Ok(MindcraftFormatConfig::default());
    };
    let path = root.join("Mind.toml");
    let refused = |why: &dyn std::fmt::Display| format!("cannot read {}: {why}", path.display());
    let mut text = Vec::new();
    let read = open_regular(&path).and_then(|mut file| file.read_to_end(&mut text));
    read.map_err(|e| refused(&e))?;
    if let Some(why) = crate::fmt::options_refusal(&String::from_utf8_lossy(&text)) {
        return Err(refused(&why));
    }
    Ok(load_manifest(&root).map_or_else(|_| Default::default(), |m| m.mindcraft.format))
}

/// Resolve positional path arguments to a list of `.mind` files.
///
/// - Empty `paths` defaults to the current directory.
/// - Files are taken as-is.
/// - Directories are walked recursively; only `*.mind` entries are kept.
fn resolve_paths(paths: &[String]) -> Result<Vec<PathBuf>, String> {
    let roots: Vec<PathBuf> = if paths.is_empty() {
        vec![std::env::current_dir().map_err(|e| format!("cannot read current directory: {e}"))?]
    } else {
        paths.iter().map(PathBuf::from).collect()
    };

    let mut out = Vec::new();
    for root in roots {
        match fs::metadata(&root) {
            Ok(found) if found.is_file() => out.push(root),
            Ok(found) if found.is_dir() => collect_mind_files(&root, &mut out)?,
            Ok(_) => return Err(format!("'{}' is no file and no folder", root.display())),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                return Err(format!("'{}' does not exist", root.display()));
            }
            Err(e) => return Err(format!("{}: cannot read: {e}", root.display())),
        }
    }
    Ok(out)
}

/// Recursively collect `*.mind` files under `dir`.
fn collect_mind_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let children: io::Result<Vec<PathBuf>> =
        fs::read_dir(dir).and_then(|entries| entries.map(|e| Ok(e?.path())).collect());
    let mut children = children.map_err(|e| format!("{}: cannot read: {e}", dir.display()))?;
    // Sorted for deterministic ordering.
    children.sort();

    for child in children {
        if child.is_dir() {
            collect_mind_files(&child, out)?;
        } else if child.extension().is_some_and(|ext| ext == "mind") {
            out.push(child);
        }
    }
    Ok(())
}

enum FileResult {
    /// Source was already canonical — no write needed.
    Clean,
    /// Source differed from canonical — file was written successfully (default mode).
    Written,
    /// Source differed from canonical — `--check`/`--diff` mode, caller must exit 1.
    Drifted,
}

fn process_file(
    path: &Path,
    check: bool,
    diff: bool,
    cfg: &MindcraftFormatConfig,
) -> Result<FileResult, String> {
    let src = read_source(path).map_err(|e| format!("cannot read: {e}"))?;
    mind_tool::check_kept(path)?;

    let formatted = format_source(&src, cfg).map_err(|e| format!("format error: {e}"))?;

    if formatted == src {
        return Ok(FileResult::Clean);
    }

    if check {
        eprintln!("would reformat: {}", path.display());
        return Ok(FileResult::Drifted);
    }

    if diff {
        let header = format!("--- {0}\n+++ {0}\n", path.display());
        print!("{}", header);
        print_unified_diff(&src, &formatted);
        return Ok(FileResult::Drifted);
    }

    // Default: write in-place via atomic rename. `format_source` has checked the text.
    replace_source(path, &src, &formatted)?;

    Ok(FileResult::Written)
}

fn run_stdin_mode(text: Vec<u8>, cfg: &MindcraftFormatConfig) -> i32 {
    let Ok(src) = String::from_utf8(text) else {
        eprintln!("error[fmt]: failed to read stdin: stream did not contain valid UTF-8");
        return 1;
    };

    match format_source(&src, cfg) {
        Ok(formatted) => {
            if let Err(e) = io::stdout().write_all(formatted.as_bytes()) {
                eprintln!("error[fmt]: failed to write stdout: {e}");
                return 1;
            }
            0
        }
        Err(e) => {
            eprintln!("error[fmt]: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_source_is_not_written() {
        let dir = tempfile::tempdir().expect("temporary fixture directory");
        let path = dir.path().join("broken.mind");
        let source = b"fn broken() { let content = format!(\"{}\", 1); }\n";
        fs::write(&path, source).expect("write fixture");

        let result = process_file(&path, false, false, &MindcraftFormatConfig::default());

        assert!(result.is_err(), "unsupported syntax must fail closed");
        assert_eq!(fs::read(&path).expect("read fixture"), source);
    }
}
