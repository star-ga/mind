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

//! AST walker that emits canonical MIND source.
//!
//! Phase 2A: no soft line-wrap. The tree gives the layout. The words come from the source
//! (`source`), because the tree does not hold each of them. Comments are attached again from
//! the [`TriviaStream`].
//!
//! - this file: the printer state, the comments, the module.
//! - `items`: declarations. `stmts`: blocks and control flow. `exprs`: expressions.

use std::collections::{BTreeMap, HashSet};

use super::FmtError;
use super::guard::Parsed;
use crate::ast::{Module, Node};
use crate::parser::directives::{active_set, directive_of};
use crate::parser::{TriviaKind, TriviaStream, is_part};
use crate::project::MindcraftFormatConfig;
use crate::type_checker::nerve_walk::{any, walk};

mod exprs;
mod items;
mod source;
mod stmts;

/// Byte-offset-to-line-number index built from a source string.
struct LineIndex {
    /// Byte offsets of each line's first character. `starts[0] == 0` always.
    starts: Vec<usize>,
}

impl LineIndex {
    fn build(src: &str) -> Self {
        let mut starts = vec![0usize];
        for (i, &b) in src.as_bytes().iter().enumerate() {
            if b == b'\n' {
                starts.push(i + 1);
            }
        }
        Self { starts }
    }

    /// Zero-based line number for `byte_offset`.
    fn line_of(&self, byte_offset: usize) -> usize {
        match self.starts.binary_search(&byte_offset) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
    }
}

/// Comments and blank lines, indexed by line number in the source.
struct TriviaMap {
    /// `(byte offset, text)` of the comments that start on each line, in order.
    comments_at: Vec<Vec<(usize, String)>>,
    /// The lines that are blank in the source.
    blank_lines: HashSet<usize>,
}

impl TriviaMap {
    fn build(trivia: &TriviaStream, lines: &LineIndex) -> Self {
        let mut comments_at = vec![Vec::new(); lines.starts.len()];
        let mut blank_lines = HashSet::new();
        for t in &trivia.0 {
            let line = lines.line_of(t.byte_offset);
            match t.kind {
                TriviaKind::BlankLine => {
                    blank_lines.insert(line);
                }
                TriviaKind::LineComment | TriviaKind::DocComment => {
                    comments_at[line].push((t.byte_offset, t.text.clone()));
                }
            }
        }
        Self {
            comments_at,
            blank_lines,
        }
    }
}

/// The most bytes of the new text for a source of `len` bytes: 64 for each byte and 1 MiB more. Each
/// line gets the whole indent of its depth, so the new text can be longer than the source.
/// In MIND: `most_text` of tools/fmt/fmt_state.mind.
fn most_text(len: usize) -> usize {
    len * 64 + (1 << 20)
}

struct Printer<'a> {
    out: String,
    cfg: &'a MindcraftFormatConfig,
    indent: usize,
    module: &'a Module,
    /// The names of the enums of the file, at any depth. Empty in a file with an import.
    enums: HashSet<&'a str>,
    /// An `import` stands somewhere in the file, so a name can be an enum of another file.
    has_import: bool,
    /// The source as written.
    src: &'a str,
    /// The source with its comments blanked: each span of the tree indexes it.
    code: &'a str,
    lines: LineIndex,
    trivia: TriviaMap,
    /// Last trivia line we've already consumed, to avoid double-emit.
    last_trivia_line: usize,
    /// The parts of the place of the next compound assignment that the parser gave a name.
    parts: BTreeMap<String, Node>,
    /// The next node is a statement: nothing reads its value. `exprs::emit` takes it.
    is_statement: bool,
}

impl Printer<'_> {
    /// Behind the bound no indent is written any more: the rest of the text grows with the source
    /// only, and [`print_module`] refuses it.
    fn push_indent(&mut self) {
        if self.out.len() > most_text(self.src.len()) {
            return;
        }
        let width = self.indent * self.cfg.indent_width as usize;
        self.out.extend(std::iter::repeat_n(' ', width));
    }

    fn push(&mut self, s: &str) {
        self.out.push_str(s);
    }

    /// Would the native compiler read the `// mind:` line `comment` as the next line of the output,
    /// and does it not read it in the source? An empty line before it keeps it so.
    fn would_count(&self, comment: &str) -> bool {
        let one = directive_of(comment);
        let after = || active_set(&format!("{}{comment}", self.out));
        one != 0 && one & !active_set(self.src) & after() != 0
    }

    /// Emit any comments and blank lines that stand before the line of the byte offset `at`
    /// in the source and are not yet written, in source order.
    fn emit_trivia_before(&mut self, at: usize) {
        self.emit_trivia_to_line(self.lines.line_of(at));
    }

    fn emit_trivia_to_line(&mut self, to: usize) {
        for line in self.last_trivia_line..to.min(self.trivia.comments_at.len()) {
            if self.trivia.blank_lines.contains(&line) && !self.out.is_empty() {
                self.out.push('\n');
            }
            for (_, comment) in std::mem::take(&mut self.trivia.comments_at[line]) {
                if self.would_count(&comment) {
                    self.push("\n");
                }
                self.push_indent();
                self.push(&comment);
                self.push("\n");
            }
        }
        self.last_trivia_line = self.last_trivia_line.max(to);
    }
}

/// Emit a canonical MIND source string for a parsed source.
///
/// `src` is the source as written; it gives the text of an `invariant` block.
///
/// # Errors
///
/// Returns [`FmtError::TooLarge`] for a text above its bound.
pub(super) fn print_module(
    parsed: &Parsed,
    cfg: &MindcraftFormatConfig,
    src: &str,
) -> Result<String, FmtError> {
    let (module, trivia, code) = parsed;
    let lines = LineIndex::build(src);
    let is_import = |node: &Node| matches!(node, Node::Import { .. });
    let has_import = module.items.iter().any(|item| any(item, &is_import));
    let mut enums = HashSet::new();
    // In a file with an import `is_split_path` never asks for a name.
    for item in module.items.iter().filter(|_| !has_import) {
        walk(item, &mut |node| {
            if let Node::EnumDef { name, .. } = node {
                enums.insert(name.as_str());
            }
        });
    }
    let mut p = Printer {
        out: String::with_capacity(src.len() + src.len() / 8),
        cfg,
        indent: 0,
        module,
        enums,
        has_import,
        src,
        code,
        trivia: TriviaMap::build(trivia, &lines),
        lines,
        last_trivia_line: 0,
        parts: BTreeMap::new(),
        is_statement: false,
    };
    for (idx, item) in module.items.iter().enumerate() {
        if p.keeps_part(item) {
            continue;
        }
        p.emit_trivia_before(item.span_start());
        p.is_statement = true;
        exprs::emit(&mut p, item);
        p.end_without_separator(
            item,
            module.items[idx + 1..].iter().find(|next| !is_part(next)),
        );
    }
    // Comments after the last item, or those of a file with no item.
    p.emit_trivia_to_line(src.lines().count());
    if p.out.len() > most_text(src.len()) {
        return Err(FmtError::TooLarge(most_text(src.len())));
    }

    // Ensure exactly one trailing newline.
    p.out.truncate(p.out.trim_end_matches('\n').len());
    if !p.out.is_empty() {
        p.out.push('\n');
    }
    Ok(p.out)
}

impl Printer<'_> {
    /// Is `stmt` a `let` that the parser made? It holds a part of the place of the next
    /// statement, and the part prints where its name stands.
    fn keeps_part(&mut self, stmt: &Node) -> bool {
        let Node::Let { name, value, .. } = stmt else {
            return false;
        };
        let part = is_part(stmt);
        if part {
            self.parts.insert(name.clone(), (**value).clone());
        }
        part
    }

    /// End `node`, a statement or an item that is printed with no `;`. The `;` comes when the
    /// next one starts with a mark that would continue it: `a` and `-b` are not `a - b`.
    fn end_without_separator(&mut self, node: &Node, next: Option<&Node>) {
        // The value of a constant, a `match` and a block are expressions; no other form that
        // ends in `}` can go on.
        let is_open = !stmts::is_block_form(node)
            || matches!(
                node,
                Node::Const { .. } | Node::Match { .. } | Node::Block { .. }
            );
        let text = self.text(node.span_start(), node.span_end());
        let continues = next.is_some_and(|n| {
            let next = &self.code[self.start(n)..];
            // `module m` with no braces, and then a block.
            let opens = text.starts_with("module") && !text.ends_with('}') && next.starts_with('{');
            // `if a { }; { … }` keeps its `;`: without it `a { }` may be a record (`parser::head`).
            let body = text.strip_suffix('}').unwrap_or_default();
            let empty = body.trim_end().ends_with('{');
            let goes_on = next.starts_with(['{', '-', '&', '[']);
            opens
                || is_open && next.starts_with(['-', '&', '|'])
                || empty && goes_on && self.ends_with_separator(node)
        });
        self.push(if continues { ";\n" } else { "\n" });
    }
}
