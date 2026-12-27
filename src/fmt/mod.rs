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

//! `mindc fmt` — Phase 2A canonical formatter.
//!
//! Entry point: [`format_source`].  Parses the source through the trivia-aware
//! front-end, then walks the AST with `printer::print_module` to emit a
//! canonicalised string.
//!
//! Phase 2A rules (no soft line-wrap):
//! - Indent `cfg.indent_width` spaces per nesting; never tabs.
//! - Single blank line between top-level items; no leading/trailing blanks.
//! - Whitespace normalisation inside expressions.
//! - Comment re-attachment from the trivia stream.
//! - Each literal, type and pattern is printed as the source spells it.
//!
//! A formatter keeps the program: before a write, `guard` compares the program of the
//! output with that of the input, and [`format_source`] refuses an output that differs.

mod before_0_10_7;
pub mod cli;
mod diff;
pub(crate) mod guard;
mod printer;
pub(crate) mod replace;
pub(crate) mod tokens;

pub(crate) use before_0_10_7::other_layout_or_none_in_0_10_6;
pub use guard::keeps_program;

use crate::parser::{ParseError, parse_for_format};
use crate::project::MindcraftFormatConfig;

/// Error type for formatting operations.
#[derive(Debug, Clone)]
pub enum FmtError {
    /// The source could not be parsed.
    ParseError(Vec<ParseError>),
    /// The new text is not the same program, or a second pass would change it. The file must
    /// stay as it is: the caller writes nothing.
    Unsafe {
        /// 1-based line in the source.
        line: usize,
        /// 1-based column in the source.
        col: usize,
        /// What would change.
        reason: String,
    },
    /// An option of `[mindcraft.format]` is out of its documented range.
    Options,
    /// The new text would have more bytes than this bound.
    TooLarge(usize),
}

/// Does each number of `[mindcraft.format]` have a value that docs/mindcraft/fmt.md permits?
/// In MIND: `cf_option` of tools/fmt/fmt_config.mind.
fn in_range(indent_width: i64, max_line_length: i64) -> bool {
    (1..=16).contains(&indent_width) && (40..=65_535).contains(&max_line_length)
}

/// Why the options in the text of a `Mind.toml` are refused. It reads the numbers as they are
/// written, because one that does not fit its type makes the whole manifest not valid.
pub(crate) fn options_refusal(manifest: &str) -> Option<FmtError> {
    let all: toml::Value = toml::from_str(manifest).ok()?;
    let format = all.get("mindcraft")?.get("format")?;
    let number = |key: &str, or: i64| format.get(key).map_or(Some(or), toml::Value::as_integer);
    let is_right = in_range(number("indent_width", 4)?, number("max_line_length", 100)?);
    (!is_right).then_some(FmtError::Options)
}

impl FmtError {
    /// A refusal at the byte offset `at` of `src`.
    fn at(src: &str, at: usize, reason: String) -> Self {
        let before = &src.as_bytes()[..at.min(src.len())];
        let line_start = before
            .iter()
            .rposition(|&b| b == b'\n')
            .map_or(0, |n| n + 1);
        FmtError::Unsafe {
            line: before.iter().filter(|&&b| b == b'\n').count() + 1,
            col: before.len() - line_start + 1,
            reason,
        }
    }
}

impl std::fmt::Display for FmtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FmtError::Unsafe { line, col, reason } => write!(
                f,
                "{line}:{col}: {reason}; the file is unchanged. This is a fault of the \
                 formatter, not of your file. Please report it with the source attached."
            ),
            FmtError::Options => f.write_str(
                "in `[mindcraft.format]`, `indent_width` must be 1 to 16 and `max_line_length` 40 \
                 to 65535",
            ),
            FmtError::TooLarge(most) => write!(
                f,
                "the new text would have more than {most} bytes (64 for each byte of the source \
                 and 1 MiB more); the file is unchanged"
            ),
            FmtError::ParseError(errs) => {
                write!(f, "parse error(s):")?;
                for e in errs {
                    if let Some(code) = e.cause_code {
                        write!(f, " [{code}]")?;
                    }
                    write!(f, " {e}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for FmtError {}

/// Format a MIND source string according to `cfg`, returning the canonical
/// representation.
///
/// The output is the same program with the same comments, and a second pass changes nothing.
/// Both are checked here for each source that the layout changes, not assumed.
///
/// # Errors
///
/// Returns [`FmtError::ParseError`] when `src` cannot be parsed, [`FmtError::Unsafe`] when
/// the output would be another program or would change again in a second pass,
/// [`FmtError::Options`] for an option out of its range, and [`FmtError::TooLarge`].
pub fn format_source(src: &str, cfg: &MindcraftFormatConfig) -> Result<String, FmtError> {
    if !in_range(cfg.indent_width.into(), cfg.max_line_length.into()) {
        return Err(FmtError::Options);
    }
    let old = parse_for_format(src).map_err(FmtError::ParseError)?;
    let out = printer::print_module(&old, cfg, src)?;
    if out == src {
        return Ok(out);
    }
    let new = guard::same_program(src, &old, &out)?;
    let again = printer::print_module(&new, cfg, &out)?;
    if again != out {
        let same = again.bytes().zip(out.bytes()).take_while(|(a, b)| a == b);
        let at = guard::place(&old.2, &new.2, same.count());
        return Err(FmtError::at(
            src,
            at,
            "a second pass would change the text again".into(),
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
