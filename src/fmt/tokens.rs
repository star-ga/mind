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

//! The tokens of a MIND source, and the canonical one-line text of a run of them.
//!
//! The syntax tree does not hold each word of the source (`u8(x)` is a cast, `0x10` is 16), so
//! the printer reads the words here and takes only the layout from the tree. The guard compares
//! the same tokens before a write.

use std::ops::Range;

use crate::parser::source_scan::word_end;
use crate::parser::{INT_SUFFIXES, Region, char_literal_end, scan_regions, string_literal_end};

/// Marks of more than one character that [`flat`] must not split.
const MARKS: [&str; 6] = ["...", "..=", "..", "->", "=>", "::"];

/// Iterator over `(byte offset, token)` of a source whose comments are blanked.
pub(crate) struct Tokens<'a> {
    src: &'a str,
    at: usize,
    after_dot: bool,
    /// The parts that are one token each and hold no other, in source order.
    whole: std::vec::IntoIter<Range<usize>>,
}

/// The tokens of a part of a source that has no `invariant` block.
pub(crate) fn tokens(src: &str) -> Tokens<'_> {
    Tokens {
        src,
        at: 0,
        after_dot: false,
        whole: Vec::new().into_iter(),
    }
}

/// The tokens of a source from its first byte. In an `invariant` block a `/* … */` and the bare
/// text of a field are one token each, as the comment scan finds them, and so is a `'` in braces:
/// a quote there opens nothing.
pub(super) fn source_tokens(src: &str) -> Tokens<'_> {
    let mut whole = Vec::new();
    scan_regions(src.as_bytes(), |region| {
        let (start, end) = match region {
            Region::Range(start, end)
            | Region::Bare(start, end)
            | Region::Apostrophe(start, end) => (start, end),
            Region::Comment(..) | Region::Str(..) => return,
        };
        let end = start + src[start..end].trim_ascii_end().len();
        if start < end {
            whole.push(start..end);
        }
    });
    Tokens {
        whole: whole.into_iter(),
        ..tokens(src)
    }
}

impl<'a> Iterator for Tokens<'a> {
    type Item = (usize, &'a str);

    fn next(&mut self) -> Option<Self::Item> {
        let b = self.src.as_bytes();
        while b.get(self.at).is_some_and(u8::is_ascii_whitespace) {
            self.at += 1;
        }
        let start = self.at;
        if self
            .whole
            .as_slice()
            .first()
            .is_some_and(|part| part.start == start)
        {
            self.at = self.whole.next()?.end;
            self.after_dot = false;
            return Some((start, &self.src[start..self.at]));
        }
        let rest = &self.src[start..];
        let first = rest.chars().next()?;
        self.at = match first {
            '"' => string_literal_end(b, start),
            '\'' => char_literal_end(b, start).unwrap_or(start + 1),
            '0'..='9' => number_end(b, start, self.after_dot),
            'a'..='z' | 'A'..='Z' | '_' => word_end(b, start),
            _ => {
                let mark = MARKS.iter().find(|m| rest.starts_with(**m));
                start + mark.map_or(first.len_utf8(), |m| m.len())
            }
        };
        self.after_dot = first == '.' && self.at == start + 1;
        Some((start, &self.src[start..self.at]))
    }
}

/// The end of the number at `start`, as the parser reads it. What follows is another token:
/// `1__0` is `1` and the name `__0`. After a `.` it is a tuple index, digits only.
fn number_end(b: &[u8], start: usize, index: bool) -> usize {
    let at = |i: usize| b.get(i).copied().unwrap_or(b' ');
    let run = |mut i: usize, radix: u32| {
        while char::from(at(i)).is_digit(radix) {
            i += 1;
        }
        i
    };
    // Decimal digits with one `_` between two of them.
    let groups = |i: usize| {
        let mut j = run(i, 10);
        while j > i && at(j) == b'_' && at(j + 1).is_ascii_digit() {
            j = run(j + 1, 10);
        }
        j
    };
    let radix = match (b[start], at(start + 1).to_ascii_lowercase()) {
        (b'0', b'x') => Some(16),
        (b'0', b'o') => Some(8),
        (b'0', b'b') => Some(2),
        _ => None,
    };
    let mut i = run(start, 10);
    if index {
        return i;
    }
    if let Some(radix) = radix {
        i = start + 2;
        while at(i) == b'_' || char::from(at(i)).is_digit(radix) {
            i += 1;
        }
    } else {
        i = groups(start);
        let integer = i;
        if at(i) == b'.' && at(i + 1).is_ascii_digit() {
            i = groups(i + 1);
        }
        if matches!(at(i), b'e' | b'E') {
            let sign = usize::from(matches!(at(i + 1), b'+' | b'-'));
            i = groups(i + 1 + sign);
        }
        if i > integer {
            return i;
        }
    }
    let suffix = &b[i..word_end(b, i)];
    let is_type = INT_SUFFIXES.iter().any(|ty| ty.as_bytes() == suffix);
    if is_type { i + suffix.len() } else { i }
}

/// An open bracket of [`flat`].
struct Open {
    /// `<` after `Tensor`: a `[` in it holds dimensions, not a type.
    tensor: bool,
    /// `(` that groups: the comma of `(x,)` stays.
    group: bool,
    commas: usize,
}

/// The canonical one-line text of a type, a pattern, a path, or the fixed words of a call form.
///
/// Each token of the source stays, except a comma before a closing bracket. A bare slice type
/// `[T]` is written `&[T]`, the one form of that type.
pub(super) fn flat(src: &str) -> String {
    let (starts, toks): (Vec<usize>, Vec<&str>) = tokens(src).unzip();
    let mut out = String::with_capacity(src.len() + 8);
    let mut open: Vec<Open> = Vec::new();
    let mut last = "";
    for (k, &tok) in toks.iter().enumerate() {
        let next = toks.get(k + 1).copied().unwrap_or("");
        match tok {
            "," if matches!(next, ")" | "]" | "}" | ">") => {
                if !(next == ")" && open.last().is_some_and(|o| o.group && o.commas == 0)) {
                    continue;
                }
            }
            "," => {
                if let Some(o) = open.last_mut() {
                    o.commas += 1;
                }
            }
            _ => {}
        }
        // `m .K` is a member of the module `m`, and `m.K` is a variant when it has an enum `m`.
        let is_split = tok == "."
            && is_word(last)
            && src[..starts[k]].ends_with(|c: char| c.is_ascii_whitespace());
        if !last.is_empty() && (is_split || needs_space(last, tok)) {
            out.push(' ');
        }
        if tok == "[" && opens_bare_slice(&toks[..=k], &toks[k + 1..], &open) {
            out.push('&');
        }
        out.push_str(tok);
        match tok {
            "(" | "[" | "{" | "<" => open.push(Open {
                tensor: tok == "<" && last == "Tensor",
                group: tok == "(" && !(is_word(last) || last == ">"),
                commas: 0,
            }),
            ")" | "]" | "}" | ">" => {
                open.pop();
            }
            _ => {}
        }
        last = tok;
    }
    if last == "," {
        out.push(' ');
    }
    out
}

fn is_word(tok: &str) -> bool {
    tok.starts_with(|c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '"' | '\''))
}

fn needs_space(a: &str, b: &str) -> bool {
    match (a, b) {
        (_, ")" | "]" | ">" | "," | ";" | "." | "::" | ":" | "=" | "<") => false,
        ("," | ";" | ":" | "{" | "->" | "mut" | "const", _) | (_, "{" | "}" | "->") => true,
        (")" | "]" | ">", _) => is_word(b),
        _ => is_word(a) && is_word(b),
    }
}

/// Is the `[` that ends `before` the start of a slice type with no `&`?
fn opens_bare_slice(before: &[&str], after: &[&str], open: &[Open]) -> bool {
    let at = before.len() - 1;
    let starts_type = match at.checked_sub(1).map(|p| before[p]) {
        None | Some("(" | "<" | "[" | ":" | "->" | "const") => true,
        Some(",") => !open.last().is_some_and(|o| o.tensor),
        Some("mut") => at < 2 || before[at - 2] != "&",
        _ => false,
    };
    let mut depth = 0usize;
    for tok in after {
        match *tok {
            "[" => depth += 1,
            "]" if depth == 0 => return starts_type,
            "]" => depth -= 1,
            ";" if depth == 0 => return false,
            _ => {}
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(src: &str) -> Vec<&str> {
        tokens(src).map(|(_, t)| t).collect()
    }

    #[test]
    fn numbers_ranges_and_quotes_are_whole_tokens() {
        assert_eq!(words("1.5e-3 0x1e-5"), ["1.5e-3", "0x1e", "-", "5"]);
        assert_eq!(words("0..n a..=9"), ["0", "..", "n", "a", "..=", "9"]);
        assert_eq!(
            words("1__0 1_0u8 1.0f32 0x_Fu8 0b12"),
            ["1", "__0", "1_0u8", "1.0", "f32", "0x_Fu8", "0b1", "2"]
        );
        assert_eq!(
            words("t.0.1 5u8.max"),
            ["t", ".", "0", ".", "1", "5u8", ".", "max"]
        );
        assert_eq!(
            words("'\"' \"a\n//b\\\"\" é"),
            ["'\"'", "\"a\n//b\\\"\"", "é"]
        );
    }

    /// The low-level-only profile has no `invariant` block.
    #[cfg(feature = "std-surface")]
    #[test]
    fn a_comment_and_the_bare_text_of_an_invariant_are_whole_tokens() {
        let src = "invariant i {\n /* \" */ a: 5\" x\n b: { it's \"}\" }\n p() {}\n}\nx = '\"'";
        let found: Vec<&str> = source_tokens(src).map(|(_, t)| t).collect();
        assert_eq!(found[3..8], ["/* \" */", "a", ":", "5\" x", "b"]);
        assert_eq!(found[9..15], ["{", "it", "'", "s", "\"}\"", "}"]);
        assert_eq!(found[found.len() - 3..], ["x", "=", "'\"'"]);
    }

    #[test]
    fn flat_text_is_canonical_and_keeps_each_word() {
        for (src, want) in [
            (
                "extern\"C\"fn( i64,... )->*const u8",
                "extern \"C\" fn(i64, ...) -> *const u8",
            ),
            ("Tensor<F32,[ N,3, ]>", "Tensor<F32, [N, 3]>"),
            ("Tensor[f32,(2,3)]", "Tensor[f32, (2, 3)]"),
            ("tensor<sparse[coo],f32[N]>", "tensor<sparse[coo], f32[N]>"),
            ("Vec<[ T ],[[u8;4]]>", "Vec<&[T], &[[u8; 4]]>"),
            ("&mut[T]", "&mut [T]"),
            ("*mut [T]", "*mut &[T]"),
            ("(T,)", "(T,)"),
            ("(T,U,)", "(T, U)"),
            ("E.V{a,b:(x,_),..}", "E.V { a, b: (x, _), .. }"),
            ("m\n . f", "m .f"),
            ("Ok(-1,)", "Ok(-1)"),
            (
                ",axes=[0,-1],keepdims=true)",
                ", axes=[0, -1], keepdims=true)",
            ),
            (",axis=0,", ", axis=0, "),
            ("map<str,array<i64>> . new", "map<str, array<i64>>.new"),
        ] {
            assert_eq!(flat(src), want, "{src}");
            assert_eq!(flat(want), want, "second pass of {src}");
        }
    }
}
