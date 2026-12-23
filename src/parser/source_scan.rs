// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Where the text of a source is not code: comments, strings, character literals and the
//! fields of an `invariant` block.
//!
//! One scan over the whole text, not one for each line: a string can span lines, so a `//` in a
//! later line of it is data, and the `"` of `'"'` opens no string. The parser, the formatter and
//! the lint rules use this scan, and the parser of an `invariant` block uses its parts, so no two
//! readers disagree on what is a comment.

/// A part of the source that is not code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Region {
    /// A `// …` comment, up to the line end.
    Comment(usize, usize),
    /// A `/* … */` comment. Only an `invariant` block has them; they do not nest.
    Range(usize, usize),
    /// A string literal with its quotes. It can span lines.
    Str(usize, usize),
    /// The value of an `invariant` field that is neither a string nor in braces (`d: 5" wide`):
    /// text up to the line end, the `}` or a `//` outside of a pair of quotes.
    Bare(usize, usize),
    /// A `'` in the braces of an `invariant` field: text. It opens no character literal.
    Apostrophe(usize, usize),
}

/// Report each region of `b` that is not code, in source order.
pub(crate) fn scan_regions(b: &[u8], mut found: impl FnMut(Region)) {
    let mut scan = Scan {
        b,
        found: &mut found,
        predicates: Vec::new(),
    };
    let mut i = 0;
    while i < b.len() {
        i = scan.step(i);
    }
}

struct Scan<'a, 'f> {
    b: &'a [u8],
    found: &'f mut dyn FnMut(Region),
    /// For each `invariant` predicate around the cursor, the open braces of its body.
    predicates: Vec<usize>,
}

impl Scan<'_, '_> {
    /// Read the token at `i` as far as the scan needs it, and return the offset after it.
    #[inline]
    fn step(&mut self, i: usize) -> usize {
        match self.b[i] {
            b'"' => self.string(i),
            b'\'' => char_literal_end(self.b, i).unwrap_or(i + 1),
            b'/' if self.b.get(i + 1) == Some(&b'/') => gap(self.b, i, false, self.found),
            b'i' => match invariant_name_end(self.b, i) {
                Some(name_end) => {
                    let open = gap(self.b, name_end, false, self.found);
                    self.fields(open + 1)
                }
                None => i + 1,
            },
            b'{' => {
                if let Some(depth) = self.predicates.last_mut() {
                    *depth += 1;
                }
                i + 1
            }
            b'}' => match self.predicates.last_mut() {
                Some(depth) if *depth > 1 => {
                    *depth -= 1;
                    i + 1
                }
                Some(_) => {
                    self.predicates.pop();
                    self.fields(i + 1)
                }
                None => i + 1,
            },
            _ => i + 1,
        }
    }

    fn string(&mut self, i: usize) -> usize {
        let end = string_literal_end(self.b, i);
        (self.found)(Region::Str(i, end));
        end
    }

    /// Read the fields of an `invariant` block. Stops after the `}` of the block, at the `(` of a
    /// predicate, whose body is code again, or before a text that is no field: code, then.
    fn fields(&mut self, mut i: usize) -> usize {
        loop {
            i = gap(self.b, i, true, self.found);
            if self.b.get(i) == Some(&b'}') {
                return i + 1;
            }
            let name_end = word_end(self.b, i);
            let colon = blanks_end(self.b, name_end);
            match self.b.get(colon) {
                Some(b':') if name_end > i => {
                    let value = gap(self.b, colon + 1, false, self.found);
                    i = field_value_end(self.b, value, self.found);
                }
                Some(b'(') if name_end > i => {
                    self.predicates.push(0);
                    return colon;
                }
                _ => return i,
            }
        }
    }
}

/// The end of the name in `invariant NAME {` at `i`, or `None` when no block opens there.
fn invariant_name_end(b: &[u8], i: usize) -> Option<usize> {
    const WORD: &[u8] = b"invariant";
    let opens = b[i..].starts_with(WORD) && (i == 0 || !is_word_byte(b[i - 1]));
    if !opens || !cfg!(feature = "std-surface") {
        return None;
    }
    let name = blanks_end(b, i + WORD.len());
    let end = word_end(b, name);
    let named = name > i + WORD.len() && end > name;
    (named && b.get(gap(b, end, false, &mut |_| {})) == Some(&b'{')).then_some(end)
}

/// The offset after the blanks, line ends and comments at `i`; `ranges` admits `/* … */`.
pub(super) fn gap(b: &[u8], mut i: usize, ranges: bool, found: &mut dyn FnMut(Region)) -> usize {
    while i < b.len() {
        match (b[i], b.get(i + 1)) {
            (b' ' | b'\t' | b'\r' | b'\n', _) => i += 1,
            (b'/', Some(b'/')) => {
                let end = find(b, i, b"\n").unwrap_or(b.len());
                found(Region::Comment(i, end));
                i = end;
            }
            (b'/', Some(b'*')) if ranges => i = range_end(b, i, found),
            _ => break,
        }
    }
    i
}

/// The end of the value of an `invariant` field at `i`: a string, a part in braces, or bare text.
pub(super) fn field_value_end(b: &[u8], i: usize, found: &mut dyn FnMut(Region)) -> usize {
    match b.get(i) {
        Some(b'"') => {
            let end = string_literal_end(b, i);
            found(Region::Str(i, end));
            end
        }
        Some(b'{') => braced_end(b, i, found),
        _ => {
            let end = bare_end(b, i);
            found(Region::Bare(i, end));
            end
        }
    }
}

/// The end of the bare text at `i`: the line end, the `}`, or a `//` outside of a pair of quotes
/// (`see "http://x"`). A quote that nothing closes (`5" wide`) is text like each other byte.
fn bare_end(b: &[u8], mut i: usize) -> usize {
    let mut pairs = true;
    while i < b.len() && !matches!(b[i], b'\n' | b'}') {
        match b[i] {
            b'"' if pairs => match quoted_end(b, i) {
                Some(end) => {
                    i = end;
                    continue;
                }
                None => pairs = false,
            },
            b'/' if b.get(i + 1) == Some(&b'/') => break,
            _ => {}
        }
        i += 1;
    }
    i
}

/// The offset after the quote that closes the one at `i` within the bare text.
fn quoted_end(b: &[u8], mut i: usize) -> Option<usize> {
    i += 1;
    loop {
        match b.get(i)? {
            b'\n' | b'}' => return None,
            b'"' => return Some(i + 1),
            b'\\' if !matches!(b.get(i + 1), Some(b'\n' | b'}')) => i += 2,
            _ => i += 1,
        }
    }
}

/// The offset after the `}` that closes the `{` at `i`. A brace in a string or in a comment does
/// not count. A `'` is text there (`it's`), so `'}'` closes and the quote of `'"'` opens a string.
fn braced_end(b: &[u8], mut i: usize, found: &mut dyn FnMut(Region)) -> usize {
    let mut depth = 0usize;
    while i < b.len() {
        match (b[i], b.get(i + 1)) {
            (b'"', _) => {
                let end = string_literal_end(b, i);
                found(Region::Str(i, end));
                i = end;
            }
            (b'\'', _) => {
                found(Region::Apostrophe(i, i + 1));
                i += 1;
            }
            (b'/', Some(b'/' | b'*')) => i = gap(b, i, true, found),
            (b'{', _) => {
                depth += 1;
                i += 1;
            }
            (b'}', _) => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => i += 1,
        }
    }
    i
}

/// The end of the `/* … */` at `i`, or the end of the text.
fn range_end(b: &[u8], i: usize, found: &mut dyn FnMut(Region)) -> usize {
    let end = find(b, i + 2, b"*/").map_or(b.len(), |at| at + 2);
    found(Region::Range(i, end));
    end
}

/// The offset of the quote that closes the string whose text starts at `i`, or the end of `b`.
pub(super) fn string_body_end(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i] != b'"' {
        i += if b[i] == b'\\' { 2 } else { 1 };
    }
    i.min(b.len())
}

/// The end of the string literal that opens at `i`, or the end of the text.
pub(crate) fn string_literal_end(b: &[u8], i: usize) -> usize {
    (string_body_end(b, i + 1) + 1).min(b.len())
}

/// The end of the character literal at `i`, or `None` when the quote opens none.
pub(crate) fn char_literal_end(b: &[u8], i: usize) -> Option<usize> {
    let width = match *b.get(i + 1)? {
        b'\\' => 2,
        0xF0.. => 4,
        0xE0.. => 3,
        0xC0.. => 2,
        _ => 1,
    };
    (b.get(i + 1 + width) == Some(&b'\'')).then_some(i + width + 2)
}

fn find(b: &[u8], from: usize, end: &[u8]) -> Option<usize> {
    let rest = b.get(from..)?;
    let at = rest.windows(end.len()).position(|w| w == end)?;
    Some(from + at)
}

pub(crate) fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

pub(crate) fn word_end(b: &[u8], mut i: usize) -> usize {
    while b.get(i).copied().is_some_and(is_word_byte) {
        i += 1;
    }
    i
}

fn blanks_end(b: &[u8], mut i: usize) -> usize {
    while matches!(b.get(i), Some(b' ' | b'\t' | b'\r')) {
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    fn regions(src: &str) -> Vec<Region> {
        let mut all = Vec::new();
        scan_regions(src.as_bytes(), |r| all.push(r));
        all
    }

    #[test]
    fn strings_over_lines_and_character_literals() {
        use Region::{Comment, Str};
        assert_eq!(regions("s = \"// no\";"), [Str(4, 11)]);
        assert_eq!(regions("\"x\"; // real"), [Str(0, 3), Comment(5, 12)]);
        assert_eq!(regions("\"a\n// b\" // c"), [Str(0, 8), Comment(9, 13)]);
        assert_eq!(regions("\"a\\\"// b\" // c"), [Str(0, 9), Comment(10, 14)]);
        for quote in ["'\"'", "'\\\"'", "'\\''", "'\\\\'", "'é'", "'😀'", "'''"] {
            let src = format!("{quote} // c");
            assert_eq!(regions(&src), [Comment(quote.len() + 1, src.len())]);
        }
        assert_eq!(regions("\"a\\"), [Str(0, 3)]);
    }

    #[cfg(feature = "std-surface")]
    #[test]
    fn the_fields_of_an_invariant() {
        use Region::{Apostrophe, Bare, Comment, Range, Str};
        assert_eq!(
            regions("invariant i { /* \" // */ }// c"),
            [Range(14, 24), Comment(26, 30)]
        );
        assert_eq!(
            regions("invariant i {\n d: 5\"\n}// c"),
            [Bare(18, 20), Comment(22, 26)]
        );
        let lone = "invariant i {\n a: 6\" // }\n b: x \"//\" // y\n}";
        assert_eq!(
            regions(lone),
            [Bare(18, 21), Comment(21, 25), Bare(30, 37), Comment(37, 41)]
        );
        assert_eq!(
            regions("invariant i { d: { '\"' // } \" } }")[..2],
            [Apostrophe(19, 20), Str(20, 29)]
        );
        let nested = "invariant i { p() { invariant j { d: \"} } d: 5\"\n} // c";
        assert_eq!(regions(nested)[..1], [Str(37, 47)]);
        // Outside of a block there is no `/* … */`, and `invariants x {` opens none.
        assert_eq!(regions("a /* // */"), [Comment(5, 10)]);
        assert_eq!(regions("invariants i { d: 5\"//\""), [Str(19, 23)]);
    }
}
