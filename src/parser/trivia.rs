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

//! Trivia layer for the MIND parser.
//!
//! Trivia records capture source elements (comments, blank lines) that the
//! main AST discards.  The trivia layer is a parallel, optional output of
//! [`parse_with_trivia`] — zero overhead when not requested.
//!
//! [`parse_with_trivia`]: super::parse_with_trivia

use std::borrow::Cow;

use super::direction::refuse_controls;
use super::source_scan::{Region, scan_regions};

/// Classification of a trivia record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TriviaKind {
    /// A `//`-prefixed comment that is NOT a doc-comment.
    ///
    /// Includes the `//` prefix up to (but not including) the trailing newline.
    LineComment,

    /// A `///`-prefixed doc-comment (`///` followed by a non-`/` byte, or
    /// by end-of-line).  `////` and beyond are [`LineComment`][TriviaKind::LineComment].
    ///
    /// Includes the `///` prefix up to (but not including) the trailing newline.
    DocComment,

    /// A line that contains only whitespace (spaces, tabs, `\r`) between two
    /// newline characters (or between start-of-file and a newline, or between a
    /// newline and end-of-file).
    ///
    /// `text` is always the empty string for blank lines.
    BlankLine,
}

/// A single trivia record captured during parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trivia {
    /// Classification of this trivia item.
    pub kind: TriviaKind,

    /// Byte offset of this record in the **original** (pre-comment-strip) source.
    ///
    /// For comments this is the offset of the first `/`.
    /// For blank lines this is the offset of the `\n` that opens the blank line
    /// (i.e. the newline immediately preceding the whitespace-only content), or
    /// `0` when the blank line occurs at the very start of the file.
    pub byte_offset: usize,

    /// Raw text of the comment, including the `//` or `///` prefix.
    ///
    /// For [`BlankLine`][TriviaKind::BlankLine] this is always `""`.
    pub text: String,
}

/// An ordered list of trivia records collected during a single parse.
///
/// Records are emitted in source order (ascending `byte_offset`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TriviaStream(pub Vec<Trivia>);

/// A source with its comments blanked: the text that the parser reads.
///
/// The bytes of a comment become ASCII spaces **in place**, so each token keeps its byte offset
/// and parser spans index the original source, which diagnostics and the formatter rely on
/// (regression cover: `tests/type_error_spans.rs` `comment_before_token_preserves_span_*`).
pub(super) struct Code<'a> {
    pub(super) text: Cow<'a, str>,
    /// Where the scan read a mark of the text of an `invariant` field that code reads otherwise:
    /// bare text with a quote or a `/*`, or a `'` in braces. Empty in a source with no `//`. The
    /// parser must meet each one in such a field: see `P::parse_code`.
    pub(super) field_marks: Vec<usize>,
    /// The refusal of a control character of the text direction (`direction.rs`).
    pub(super) direction: Result<(), super::ParseError>,
}

impl<'a> Code<'a> {
    pub(super) fn new(input: &'a str) -> Self {
        if input.as_bytes().contains(&b'/') && input.contains("//") {
            return Self::scan(input, None);
        }
        Self {
            text: Cow::Borrowed(input),
            field_marks: Vec::new(),
            direction: refuse_controls(input),
        }
    }

    /// Blank the comments of `input`, and record them and the blank lines in source order.
    pub(super) fn with_trivia(input: &str) -> (Self, TriviaStream) {
        let mut records = Vec::new();
        let code = Self::scan(input, Some(&mut records));
        (code, TriviaStream(records))
    }

    fn scan(input: &str, mut records: Option<&mut Vec<Trivia>>) -> Self {
        let bytes = input.as_bytes();
        let mut out = bytes.to_vec();
        let has_slashes = input.contains("//");
        let mut field_marks = Vec::new();
        let mut strings: Vec<(usize, usize)> = Vec::new();
        scan_regions(bytes, |region| match region {
            Region::Comment(start, end) => {
                out[start..end].fill(b' ');
                if let Some(records) = &mut records {
                    records.push(Trivia {
                        kind: classify_comment(&bytes[start..end]),
                        byte_offset: start,
                        text: input[start..end].to_string(),
                    });
                }
            }
            Region::Str(start, end) if records.is_some() => strings.push((start, end)),
            Region::Bare(start, end) if has_slashes => {
                let text = &input[start..end];
                if text.contains(['"', '\'']) || text.contains("/*") {
                    field_marks.push(start);
                }
            }
            Region::Apostrophe(start, _) if has_slashes => field_marks.push(start),
            _ => {}
        });
        if let Some(records) = records {
            collect_blank_lines(bytes, &strings, records);
        }
        let text = String::from_utf8(out)
            .expect("blanking comment bytes with ASCII spaces preserves UTF-8");
        Self {
            text: Cow::Owned(text),
            field_marks,
            direction: refuse_controls(input),
        }
    }
}

/// `input` with each line comment blanked: the text the parser reads.
pub(crate) fn blank_comments(input: &str) -> String {
    Code::new(input).text.into_owned()
}

/// `input` with each comment and each text blanked: the words that are code.
#[cfg(all(feature = "cross-module-imports", feature = "std-surface"))]
pub(crate) fn blank_comments_and_texts(input: &str) -> String {
    let mut out = input.as_bytes().to_vec();
    scan_regions(input.as_bytes(), |region| {
        if let Region::Comment(start, end) | Region::Str(start, end) = region {
            out[start..end].fill(b' ');
        }
    });
    String::from_utf8(out).unwrap_or_else(|_| input.to_string())
}

/// Add a record for each blank line that does not start inside a string, in source order.
fn collect_blank_lines(bytes: &[u8], strings: &[(usize, usize)], records: &mut Vec<Trivia>) {
    let mut strings = strings.iter().peekable();
    let mut start = 0;
    for line in bytes.split_inclusive(|&b| b == b'\n') {
        while strings.next_if(|(_, end)| *end <= start).is_some() {}
        let in_string = strings.peek().is_some_and(|(open, _)| *open < start);
        if !in_string && is_blank_line(line.strip_suffix(b"\n").unwrap_or(line)) {
            records.push(Trivia {
                kind: TriviaKind::BlankLine,
                byte_offset: start,
                text: String::new(),
            });
        }
        start += line.len();
    }
    records.sort_by_key(|t| t.byte_offset);
}

/// Classify comment bytes (starting with `//`) as `DocComment` or
/// `LineComment`.
///
/// Rule: `///` where the fourth byte (index 3) is NOT `/` (or the comment is
/// exactly 3 bytes long) → `DocComment`.  All other `//`-prefixed text →
/// `LineComment`.
fn classify_comment(bytes: &[u8]) -> TriviaKind {
    // Must start with `//`; check for third `/`.
    if bytes.len() >= 3 && bytes[2] == b'/' {
        // Potential doc-comment.  The fourth byte must be non-`/` (or absent).
        let fourth_is_slash = bytes.get(3) == Some(&b'/');
        if !fourth_is_slash {
            return TriviaKind::DocComment;
        }
    }
    TriviaKind::LineComment
}

/// Detect whether a sequence of bytes (a single line's content after
/// comment-stripping) is entirely whitespace.
///
/// Returns `true` for empty slices, and for slices containing only
/// `' '`, `'\t'`, or `'\r'`.
fn is_blank_line(bytes: &[u8]) -> bool {
    bytes.iter().all(|&b| b == b' ' || b == b'\t' || b == b'\r')
}

/// [`parse_with_trivia`](super::parse_with_trivia) with no cross-module resolution: the
/// parse a standalone `mindc fmt` sees, whatever project table the caller has installed.
///
/// A layout formatter must print what the source says. `mindc check` formats inside a
/// project scope, where the parser rewrote an imported type `a.E` to its registry key, so the
/// printed file lost `a.` and the formatter refused it; `check` then reported nothing.
///
/// The third part is `input` with its comments blanked: each span of the module indexes it.
pub fn parse_for_format(
    input: &str,
) -> Result<(super::Module, TriviaStream, String), Vec<super::ParseError>> {
    let (code, trivia) = Code::with_trivia(input);
    let mut p = super::P::new(&code.text);
    p.enum_scope = crate::qualified_enums::ParseScope::default();
    let module = p.parse_code(&code).map_err(|e| vec![e])?;
    Ok((module, trivia, code.text.into_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_line_comment() {
        assert_eq!(classify_comment(b"// hello"), TriviaKind::LineComment);
        assert_eq!(classify_comment(b"//no space"), TriviaKind::LineComment);
        assert_eq!(classify_comment(b"////"), TriviaKind::LineComment);
        assert_eq!(classify_comment(b"////doc"), TriviaKind::LineComment);
    }

    #[test]
    fn classify_doc_comment() {
        assert_eq!(classify_comment(b"/// doc"), TriviaKind::DocComment);
        assert_eq!(classify_comment(b"///"), TriviaKind::DocComment);
        assert_eq!(classify_comment(b"/// "), TriviaKind::DocComment);
    }

    #[test]
    fn a_blank_line_inside_a_string_is_no_blank_line() {
        let (_, trivia) = Code::with_trivia("\"a\n\nb\"\n\nc\n");
        let offsets: Vec<usize> = trivia.0.iter().map(|t| t.byte_offset).collect();
        assert_eq!(offsets, [7]);
    }

    #[test]
    fn blank_line_detection() {
        assert!(is_blank_line(b""));
        assert!(is_blank_line(b"   "));
        assert!(is_blank_line(b"\t\r"));
        assert!(!is_blank_line(b"  x  "));
    }

    #[test]
    fn strip_preserves_line_count() {
        let src = "fn foo() {\n    // comment\n    let x = 1;\n}\n";
        let stripped = Code::new(src).text;
        assert_eq!(
            src.lines().count(),
            stripped.lines().count(),
            "line count must be preserved"
        );
    }

    #[test]
    fn strip_with_trivia_collects_comments() {
        let src = "// line comment\n/// doc\nlet x = 1; // trailing\n";
        let (code, stream) = Code::with_trivia(src);

        assert_eq!(stream.0.len(), 3);
        assert_eq!(stream.0[0].kind, TriviaKind::LineComment);
        assert_eq!(stream.0[0].byte_offset, 0);
        assert_eq!(stream.0[0].text, "// line comment");

        assert_eq!(stream.0[1].kind, TriviaKind::DocComment);
        assert_eq!(stream.0[1].byte_offset, 16);
        assert_eq!(stream.0[1].text, "/// doc");

        assert_eq!(stream.0[2].kind, TriviaKind::LineComment);
        // "let x = 1; " is 11 chars; comment starts at offset 16+8+11 = 35
        // line 3 starts at offset 16 + 8 = 24; "let x = 1; " = 11 bytes → 35
        assert_eq!(stream.0[2].byte_offset, 35);
        assert_eq!(stream.0[2].text, "// trailing");

        // Each byte keeps its offset.
        assert_eq!(code.text.len(), src.len());
        assert_eq!(code.text, Code::new(src).text);
    }

    #[test]
    fn a_source_without_two_slashes_is_not_copied() {
        assert!(matches!(
            Code::new("let x = 1 / 2;\n").text,
            Cow::Borrowed(_)
        ));
    }
}
