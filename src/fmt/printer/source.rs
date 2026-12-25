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

//! Reading the words of the source that the tree does not hold.

use super::Printer;
use crate::ast::{Literal, Node, Span};
use crate::fmt::tokens::{flat, tokens};
use crate::parser::source_scan::is_word_byte;

impl<'a> Printer<'a> {
    /// The first byte of `node`. The parser starts the span of `b"x"` at the quote.
    pub(super) fn start(&self, node: &Node) -> usize {
        let at = node.span_start();
        let b = self.code.as_bytes();
        let prefixed = b.get(at) == Some(&b'"')
            && at > 0
            && b[at - 1] == b'b'
            && (at < 2 || !is_word_byte(b[at - 2]));
        at - usize::from(prefixed)
    }

    /// The source between two offsets, with its comments blanked and no blanks at the ends.
    pub(super) fn text(&self, from: usize, to: usize) -> &'a str {
        self.code[from.min(to)..to].trim()
    }

    /// Print the source between two offsets as canonical one-line text.
    pub(super) fn push_flat(&mut self, from: usize, to: usize) {
        let text = self.text(from, to);
        if text.bytes().all(is_word_byte) {
            self.push(text);
        } else {
            self.push(&flat(text));
        }
    }

    /// The offset of the first token `word` at or after `from`, or the end of the text.
    pub(super) fn find(&self, from: usize, word: &str) -> usize {
        tokens(&self.code[from..])
            .find(|(_, tok)| *tok == word)
            .map_or(self.code.len(), |(at, _)| from + at)
    }

    /// The word that ends before `at`, or `""`.
    fn word_before(&self, at: usize) -> &'a str {
        let before = self.code[..at].trim_end();
        let start = before.bytes().rposition(|b| !is_word_byte(b));
        &before[start.map_or(0, |n| n + 1)..]
    }

    /// The dotted name that starts at `at`, up to the first other token or blank.
    pub(super) fn path_at(&self, at: usize) -> &'a str {
        let rest = &self.code[at..];
        let end = rest.bytes().position(|b| !is_word_byte(b) && b != b'.');
        &rest[..end.unwrap_or(rest.len())]
    }

    /// Did the source write `;` after `node`?
    pub(super) fn ends_with_separator(&self, node: &Node) -> bool {
        let (from, to) = (node.span_start(), node.span_end());
        self.text(from, to).ends_with(';') || self.code[to..].trim_start().starts_with(';')
    }

    /// Is `node` a `let` of a struct pattern? The parser keeps it as a `match` of one arm.
    pub(super) fn is_record_let(&self, node: &Node) -> bool {
        matches!(node, Node::Match { span, .. }
            if self.text(span.start(), span.end()).starts_with("let"))
    }

    /// Did the source write a blank between `node` and a `.`, where the blank counts?
    /// `a::b .c` is a field of `a::b`, and `a::b.c` is one path. So it is for `tensor .sum()`,
    /// for the name of an enum, and for `5 .0`, which is no float. The enums of other files are
    /// not known here, so in a file with an import each name keeps its blank.
    pub(super) fn is_split_path(&self, node: &Node) -> bool {
        let Node::Lit(literal, span) = node else {
            return false;
        };
        let name = self.text(span.start(), span.end());
        let rest = &self.code[span.start() + name.len()..];
        let Some(field) = rest.trim_start().strip_prefix('.') else {
            return false;
        };
        let is_enum = |item: &Node| matches!(item, Node::EnumDef { name: n, .. } if n == name);
        let counts = match literal {
            Literal::Int(_) if matches!(name, "true" | "false") => true,
            Literal::Int(_) => field.starts_with(|c: char| c.is_ascii_digit()),
            Literal::Ident(_) => {
                let is_path = name == "tensor" || name.contains([':', '.']);
                is_path || self.has_import || self.module.items.iter().any(is_enum)
            }
            _ => false,
        };
        counts && !rest.starts_with('.') && !field.starts_with('.')
    }

    /// Was `if` written after `else` with no brace?
    pub(super) fn is_else_if(&self, node: &Node) -> bool {
        matches!(node, Node::If { .. }) && self.word_before(node.span_start()) == "else"
    }

    /// Print `pub ` for an item that the source marks so. The tree holds it for some items only.
    pub(super) fn push_pub(&mut self, span: Span) {
        if self.word_before(span.start()) == "pub" {
            self.push("pub ");
        }
    }

    /// Print `name=` before an argument that the source names.
    pub(super) fn push_argument_name(&mut self, arg: &Node) {
        let before = self.code[..self.start(arg)].trim_end();
        if let Some(before) = before.strip_suffix('=') {
            self.push(self.word_before(before.len()));
            self.push("=");
        }
    }

    /// Print the source of `span` as written, with the comments in it.
    pub(super) fn push_verbatim(&mut self, span: Span) {
        let (from, to) = (span.start(), span.end());
        self.push(&self.src[from..to]);
        for line in self.lines.line_of(from)..=self.lines.line_of(to) {
            self.trivia.comments_at[line].retain(|(at, _)| *at < from || *at >= to);
            self.trivia.blank_lines.remove(&line);
        }
    }
}
