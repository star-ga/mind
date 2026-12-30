// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Characters that make a source look different from the one the compiler reads are refused: a
//! bidirectional control character in code or in a comment, where an editor can show another order
//! (in a literal it is data), and a carriage return with no line feed behind it in a comment or a
//! string, where an editor can show a new line. The twin is `tools/front/front_view.mind`.

use std::ops::Range;

use super::ParseError;
use super::source_scan::{Region, scan_regions};

/// Is a control character of U+202A..=U+202E or U+2066..=U+2069 at `i`?
fn control_at(b: &[u8], i: usize) -> bool {
    matches!(
        b.get(i..i + 3),
        Some([0xE2, 0x80, 0xAA..=0xAE] | [0xE2, 0x81, 0xA6..=0xA9])
    )
}

/// Is a carriage return at `i` that is no part of a line end? The one that ends the text hides nothing.
fn lone_return_at(b: &[u8], i: usize) -> bool {
    b[i] == b'\r' && b.get(i + 1).is_some_and(|&next| next != b'\n')
}

const BLOCK: usize = 64;

/// Refuse the first character of `src` that shows another text than the one the compiler reads.
pub(super) fn refuse_controls(src: &str) -> Result<(), ParseError> {
    let b = src.as_bytes();
    // Every control character starts with this byte, and few sources have one. A look at a whole
    // block with no early end is the form that takes many bytes in one step.
    let seen = |any: u8, &byte: &u8| any | u8::from(byte == 0xE2) | u8::from(byte == b'\r');
    let blocks = b.chunks(BLOCK).enumerate();
    let some = blocks.filter(|(_, block)| block.iter().fold(0, seen) != 0);
    let places = some.flat_map(|(n, block)| n * BLOCK..n * BLOCK + block.len());
    let odd = |&i: &usize| b[i] == 0xE2 && control_at(b, i) || lone_return_at(b, i);
    let mut found = places.filter(odd);
    let Some(first) = found.next() else {
        return Ok(());
    };
    let (mut strings, mut texts) = (Vec::new(), Vec::new());
    scan_regions(b, |region| match region {
        Region::Str(start, end) => strings.push(start..end),
        Region::Comment(start, end) | Region::Range(start, end) | Region::Bare(start, end) => {
            texts.push(start..end)
        }
        Region::Apostrophe(..) => {}
    });
    // The regions are in source order, so one search finds the one around `i`.
    let within = |regions: &[Range<usize>], i: usize| {
        let next = regions.partition_point(|r| r.end <= i);
        regions.get(next).is_some_and(|r| r.contains(&i))
    };
    let is_refused = |i: usize| {
        let (string, text) = (within(&strings, i), within(&texts, i));
        if b[i] == b'\r' {
            return string || text;
        }
        let quoted = i > 0 && b[i - 1] == b'\'' && b.get(i + 3) == Some(&b'\'');
        !string && (text || !quoted)
    };
    let Some(offset) = std::iter::once(first).chain(found).find(|&i| is_refused(i)) else {
        return Ok(());
    };
    let message = if b[offset] == b'\r' {
        "carriage return with no line feed behind it in a comment or a string; an editor can show \
         a new line there (a string takes `\\r`)"
    } else {
        "bidirectional control character outside a string literal; \
         it can make the source read differently from how it compiles"
    };
    Err(ParseError {
        offset,
        message: message.into(),
        cause_code: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_control_character_is_refused_outside_of_literals_only() {
        assert!(refuse_controls("// \u{2066}").is_err());
        assert!(refuse_controls("a \u{202A}").is_err());
        assert!(refuse_controls("// '\u{202A}'").is_err());
        assert!(refuse_controls("\"\u{202E}\"").is_ok());
        assert!(refuse_controls("'\u{2069}'").is_ok());
        assert!(refuse_controls("\u{2028} \u{200F}").is_ok());
        // A quote in a comment hides no later character.
        assert!(refuse_controls("// \"\nx \u{202E}\n\"").is_err());
        assert!(refuse_controls("\"\u{202E}\" x \u{202E}").is_err());
    }

    /// Around the end of a block, and in a short last one.
    #[test]
    fn a_control_character_is_found_at_each_place() {
        for at in 2..3 * BLOCK {
            for (odd, end) in [("\u{202E}", ""), ("\r", "x"), ("\u{2069}", "\u{2500}")] {
                let source = format!("//{}{odd}{end}", "\u{e9}".repeat(at / 2 - 1));
                let place = source.len() - odd.len() - end.len();
                let found = refuse_controls(&source).err().map(|e| e.offset);
                assert_eq!(found, Some(place), "{at}");
            }
        }
        assert!(refuse_controls(&"// \u{2500}\r\n".repeat(100)).is_ok());
    }

    #[test]
    fn a_lone_carriage_return_is_refused_in_a_comment_and_in_a_string() {
        let at = |src| refuse_controls(src).err().map(|e| e.offset);
        assert_eq!(at("// a\r b\n"), Some(4));
        assert_eq!(at("x // a\r\r\n"), Some(6));
        assert_eq!(at("s = \"a\rb\""), Some(6));
        assert_eq!(at("// a\r\nx \"a\r\nb\"\r\n"), None);
        assert_eq!(at("// a\r"), None);
        // It is a blank in code.
        assert_eq!(at("fn f() {\r}\r// a\r\n"), None);
        assert_eq!(at("x\ry // a\n// \u{202E}"), Some(12));
    }
}
