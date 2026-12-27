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

//! The guard of every command that writes a MIND source: the new text is the same program.
//!
//! Before a write the new text is parsed. Its tokens, its tree and its comments are compared
//! with those of the old text. The check knows nothing of the printer, so a printer fault
//! becomes a refusal and never a changed program.

use std::fmt::Write;

use super::FmtError;
use super::tokens::{source_tokens, tokens};
use crate::ast::{Module, Node};
use crate::parser::directives::{active_set, directive_of};
use crate::parser::{TriviaKind, TriviaStream, blank_comments, parse_for_format};

/// A parsed source: the tree, the comments, and the text with its comments blanked.
pub(super) type Parsed = (Module, TriviaStream, String);

/// Refuse `after` unless it holds the program and the comments of `before`.
///
/// # Errors
///
/// [`FmtError::ParseError`] when `before` cannot be parsed, [`FmtError::Unsafe`] when the
/// program of `after` is another one.
pub fn keeps_program(before: &str, after: &str) -> Result<(), FmtError> {
    let old = parse_for_format(before).map_err(FmtError::ParseError)?;
    same_program(before, &old, after).map(|_| ())
}

/// Compare `after` with the parsed `before`, and return the parse of `after`.
pub(super) fn same_program(before: &str, old: &Parsed, after: &str) -> Result<Parsed, FmtError> {
    let refuse = |at: usize, reason: String| FmtError::at(before, at, reason);
    let new_code = blank_comments(after);
    same_tokens(&old.2, &new_code)
        .map_err(|(at, word)| refuse(at, format!("`{word}` would be lost or changed")))?;
    let new = parse_for_format(after).map_err(|errors| {
        let at = place(&old.2, &new_code, errors[0].offset);
        refuse(at, format!("the new text does not parse: {}", errors[0]))
    })?;
    let (old_items, new_items) = (&old.0.items, &new.0.items);
    for (k, item) in old_items.iter().enumerate() {
        if new_items.get(k).map(shape) != Some(shape(item)) {
            return Err(refuse(
                item.span_start(),
                "the new text has another meaning".into(),
            ));
        }
    }
    if new_items.len() != old_items.len() {
        return Err(refuse(before.len(), "the new text has more items".into()));
    }
    let (was, is) = (comments(&old.1), comments(&new.1));
    if let Some(k) =
        (0..was.len().max(is.len())).find(|&k| was.get(k).map(|c| c.1) != is.get(k).map(|c| c.1))
    {
        let at = was.get(k).map_or(before.len(), |c| c.0);
        return Err(refuse(at, "a comment would be lost or changed".into()));
    }
    // The comments are the same, so the old text has the line of each directive.
    let switched = active_set(before) ^ active_set(after);
    if switched != 0 {
        let line = was.iter().find(|c| directive_of(c.1) & switched != 0);
        let reason = "a `// mind:` line would be switched on or off";
        return Err(refuse(line.map_or(0, |c| c.0), reason.into()));
    }
    Ok(new)
}

/// The offset in `old` of the word that stands at `at` in `new`. Both hold the same words.
pub(super) fn place(old: &str, new: &str, at: usize) -> usize {
    let words = |src| source_tokens(src).filter(|(_, tok)| counts(tok));
    let read = words(new).take_while(|(offset, _)| *offset < at).count();
    words(old).nth(read).map_or(old.len(), |(offset, _)| offset)
}

/// Does `tok` count as a word of the program? `;` and `,` separate: the tree has their effect.
fn counts(tok: &str) -> bool {
    !matches!(tok, ";" | ",")
}

/// Compare the tokens. The layout may write `use` as `import`, `::` as `.` in that path, and
/// `[T]` as `&[T]`.
fn same_tokens<'a>(old: &'a str, new: &str) -> Result<(), (usize, &'a str)> {
    let mut new = source_tokens(new)
        .map(|(_, tok)| tok)
        .filter(|tok| counts(tok));
    let mut last = (0, "");
    for (at, tok) in source_tokens(old).filter(|(_, tok)| counts(tok)) {
        let mut found = new.next();
        if found == Some("&") && tok != "&" {
            found = new.next();
        }
        let same = match (tok, found) {
            ("use", Some("import")) | ("::", Some(".")) => true,
            // A block comment, the one long token with a `/`: blanks at a line end are layout.
            (tok, Some(found)) if tok.len() > 1 && tok.starts_with('/') => {
                let found = found.lines().map(str::trim_end);
                tok.lines().map(str::trim_end).eq(found)
            }
            (tok, found) if found == Some(tok) => true,
            // The scan reads `x.invariant i { d: f(1) }` as a block. The parser reads a record, so
            // the text of `d` is more than one token.
            (tok, found) => {
                let mut words = tokens(tok).map(|(_, tok)| tok).filter(|tok| counts(tok));
                found.is_some() && found == words.next() && words.all(|w| new.next() == Some(w))
            }
        };
        if !same {
            return Err((at, tok));
        }
        last = (at, tok);
    }
    new.next().map_or(Ok(()), |_| Err(last))
}

/// The comments with their offsets. Blanks at the end of a comment are layout.
fn comments(trivia: &TriviaStream) -> Vec<(usize, &str)> {
    let records = trivia.0.iter();
    let comments = records.filter(|t| t.kind != TriviaKind::BlankLine);
    comments
        .map(|t| (t.byte_offset, t.text.trim_end()))
        .collect()
}

/// The tree of `node` as text, with no positions.
///
/// It is the derived `Debug` text, so a field that is added to the tree is compared too, with
/// no list to keep.
pub(crate) fn shape(node: &Node) -> String {
    let mut text = NoSpans::default();
    write!(text, "{node:?}").expect("writing to a string cannot fail");
    text.out
}

/// A writer that leaves out each `Span { … }` that a derived `Debug` prints.
#[derive(Default)]
struct NoSpans {
    out: String,
    in_span: bool,
}

impl std::fmt::Write for NoSpans {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        if self.in_span {
            self.in_span = s != " }";
        } else if s == "Span" && !self.out.ends_with('"') {
            self.in_span = true;
        } else {
            self.out.push_str(s);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn verdict(before: &str, after: &str) -> Option<String> {
        keeps_program(before, after).err().map(|e| e.to_string())
    }

    #[test]
    fn layout_and_the_listed_rewrites_pass() {
        for (before, after) in [
            ("fn f() -> i64 { 1 + 2 }", "fn f() -> i64 {\n    1 + 2\n}\n"),
            ("use a::b;", "import a.b;\n"),
            ("fn f(x: [u8]) {}", "fn f(x: &[u8]) {\n}\n"),
            ("let a = f(1, 2,)", "let a = f(1, 2);"),
            ("let a = 1 // c  \n", "let a = 1 // c\n"),
        ] {
            assert_eq!(verdict(before, after), None, "{before} -> {after}");
        }
    }

    #[test]
    fn each_kind_of_change_is_refused_with_its_line() {
        for (before, after, line, reason) in [
            (
                "let a = 1\nx *= 3 + 4",
                "let a = 1\nx = x * 3 + 4",
                "2:3",
                "`*`",
            ),
            ("let a = 1\nx = (3)", "let a = 1\nx = 3", "2:5", "`(`"),
            ("let a = 16", "let a = 0x10", "1:9", "`16`"),
            // The tokens agree and the tree does not: a lost `;`, a lost comma of a pair.
            ("let a = 1;\n-b", "let a = 1\n-b", "1:1", "meaning"),
            ("let a = f(1, -2)", "let a = f(1 -2)", "1:1", "meaning"),
            ("let a = 1\n// c", "let a = 1\n// d", "2:1", "comment"),
            ("let a = 1\n// c", "let a = 1", "2:1", "comment"),
            // The same comment with another effect.
            (
                "\n// mind: native_alloc = bump\nlet a = 1",
                "// mind: native_alloc = bump\nlet a = 1",
                "2:1",
                "switched on or off",
            ),
            (
                "// mind: native_opt = full\nlet a = 1",
                "\n// mind: native_opt = full\nlet a = 1",
                "1:1",
                "switched on or off",
            ),
            ("let a = \"x  \ny\"", "let a = \"x\ny\"", "1:9", "`\"x"),
            (
                "let a = 1\nlet b = f(2, 3)",
                "let a = 1\nlet b = f(2 3)",
                "2:14",
                "parse",
            ),
        ] {
            let text = verdict(before, after).unwrap_or_else(|| panic!("passed: {after}"));
            assert!(
                text.starts_with(line) && text.contains(reason),
                "{after}: {text}"
            );
        }
    }

    /// The low-level-only profile has no `invariant` block.
    #[cfg(feature = "std-surface")]
    #[test]
    fn a_block_comment_is_one_word_and_its_line_ends_are_layout() {
        let old = "invariant i {\n  /* a \"  \n b */  \n  c: 1\n}\n";
        let new = "invariant i {\n  /* a \"\n b */\n  c: 1\n}\n";
        assert_eq!(verdict(old, new), None);
        let text = verdict(new, &new.replace("a \"", "b \"")).expect("refused");
        assert!(text.starts_with("2:3: `/*"), "{text}");
    }

    /// `invariant` as the name of a field, before a record on the same line.
    ///
    /// Mutant: compare the text of a field as one word only.
    #[cfg(feature = "std-surface")]
    #[test]
    fn the_text_of_a_field_of_a_block_is_one_word_and_that_of_a_record_is_not() {
        let old = "x.invariant i { d: f(-1, \"b\") }";
        let new = "x.invariant\ni { d: f(-1, \"b\") }\n";
        assert_eq!(verdict(old, new), None);
        let text = verdict(old, &new.replace("-1", "-2")).expect("refused");
        assert!(text.starts_with("1:20: `f(-1"), "{text}");
        let block = "invariant i {\n  d: 5 wide\n}\n";
        assert!(verdict(block, &block.replace("5 wide", "5  wide")).is_some());
    }

    #[test]
    fn a_name_that_reads_like_a_span_is_compared() {
        let item = |src: &str| shape(&parse_for_format(src).expect("parses").0.items[0]);
        assert_ne!(item("let Span = a"), item("let Span = b"));
        assert_ne!(item("Span"), item("Spam"));
        assert_eq!(item("let a = b"), item("let  a  =  b"));
    }
}
