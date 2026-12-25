// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A bidirectional control character in code or in a comment is refused: an editor can show such a
//! source in another order than the one the compiler reads. In a literal it is data.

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

/// Refuse the first control character of `src` that is in no string and in no character literal.
pub(super) fn refuse_controls(src: &str) -> Result<(), ParseError> {
    let b = src.as_bytes();
    // Every such character starts with this byte, and few sources have one.
    if src.is_ascii() || !b.contains(&0xE2) {
        return Ok(());
    }
    let mut found = (0..b.len()).filter(|&i| b[i] == 0xE2 && control_at(b, i));
    let Some(first) = found.next() else {
        return Ok(());
    };
    let (mut strings, mut comments) = (Vec::new(), Vec::new());
    scan_regions(b, |region| match region {
        Region::Str(start, end) => strings.push(start..end),
        Region::Comment(start, end) | Region::Range(start, end) => comments.push(start..end),
        _ => {}
    });
    // The regions are in source order, so one search finds the one around `i`.
    let within = |regions: &[Range<usize>], i: usize| {
        let next = regions.partition_point(|r| r.end <= i);
        regions.get(next).is_some_and(|r| r.contains(&i))
    };
    let is_data = |i: usize| {
        let quoted = i > 0 && b[i - 1] == b'\'' && b.get(i + 3) == Some(&b'\'');
        within(&strings, i) || quoted && !within(&comments, i)
    };
    match std::iter::once(first).chain(found).find(|&i| !is_data(i)) {
        None => Ok(()),
        Some(offset) => Err(ParseError {
            offset,
            message: "bidirectional control character outside a string literal; \
                      it can make the source read differently from how it compiles"
                .into(),
            cause_code: None,
        }),
    }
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
}
