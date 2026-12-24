// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The `// mind: …` lines of a source: which are active, and why another one is not.
//!
//! The native compiler reads two kinds of them (`nbas_directive` of nb_alloc_select.mind and
//! `nbo_directive_full` of nb_opt_level.mind). It takes an exact line in an exact place and says
//! nothing about any other. This file is the one place of the host that knows the same rule: the
//! formatter keeps the active ones, and a warning names each other one.
//! `tests/directive_lines.rs` compares it with the images of the native compiler.

use super::source_scan::{Region, scan_regions};

const OPT_FULL: &str = "// mind: native_opt = full";
const ALLOC_BUMP: &str = "// mind: native_alloc = bump";
const ALLOC_RET0: &str = "// mind: native_alloc = ret0";

/// The directives that the comment `text` spells, as a set: 1 = full, 2 = bump, 4 = ret0.
/// One carriage return is a part of the line end, and the reader of `full` stops at the first one.
pub(crate) fn directive_of(text: &str) -> u8 {
    match text.strip_suffix('\r').unwrap_or(text) {
        text if text.split('\r').next() == Some(OPT_FULL) => 1,
        ALLOC_BUMP => 2,
        ALLOC_RET0 => 4,
        _ => 0,
    }
}

/// The set of the directives that the native compiler reads in `source`: in the comment lines at
/// the top, which end at the first line that does not begin with `//`.
pub(crate) fn active_set(source: &str) -> u8 {
    let top = source.split('\n').take_while(|line| line.starts_with("//"));
    top.enumerate().fold(0, |set, (n, line)| {
        let one = directive_of(line);
        set | if n > 0 { one & !1 } else { one }
    })
}

/// One `// mind: …` comment of a source.
pub(crate) struct Directive<'a> {
    pub(crate) at: usize,
    /// The comment, with the blanks behind it.
    pub(crate) text: &'a str,
    /// Why the line has no effect, or `None` when it is active.
    pub(crate) inactive: Option<&'static str>,
}

/// Each comment of `source` that reads `// mind: …`, in source order.
pub(crate) fn directives(source: &str) -> Vec<Directive<'_>> {
    let mut found = Vec::new();
    if !source.contains("mind:") {
        return found;
    }
    let lines = source.split_inclusive('\n');
    let top: usize = lines
        .take_while(|line| line.starts_with("//"))
        .map(str::len)
        .sum();
    let bump = active_set(source) & directive_of(ALLOC_BUMP) != 0;
    scan_regions(source.as_bytes(), |region| {
        let Region::Comment(at, end) = region else {
            return;
        };
        let text = &source[at..end];
        if text[2..].trim_start().starts_with("mind:") {
            let inactive = why_inactive(source, at, text, top, bump);
            found.push(Directive { at, text, inactive });
        }
    });
    found
}

fn why_inactive(
    source: &str,
    at: usize,
    text: &str,
    top: usize,
    bump: bool,
) -> Option<&'static str> {
    let one = directive_of(text.trim_end());
    if one == 0 {
        return Some(
            "its text is unknown; the lines are `// mind: native_alloc = bump`, \
             `// mind: native_alloc = ret0` and `// mind: native_opt = full`",
        );
    }
    if directive_of(text) == 0 {
        return Some("blanks stand behind it");
    }
    if at > 0 && !source[..at].ends_with('\n') {
        return Some("it does not begin in the first column of its line");
    }
    if at >= top {
        return Some(
            "it does not stand in the comment lines at the top of the file, which an empty line ends",
        );
    }
    if one == 1 && at > 0 {
        return Some("it is not the first line of the file");
    }
    (one == 4 && bump).then_some("the line `// mind: native_alloc = bump` of the same file wins")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// For each directive of `source`: `None` for an active one, or the reason.
    fn reasons(source: &str) -> Vec<Option<&'static str>> {
        directives(source).iter().map(|d| d.inactive).collect()
    }

    #[test]
    fn an_active_line_has_no_reason() {
        for source in [
            "// mind: native_alloc = bump",
            "// mind: native_alloc = ret0\nlet a = 1",
            "// mind: native_opt = full\r\nlet a = 1",
            "// mind: native_opt = full\r x \nlet a = 1",
            "// text\n//\n// mind: native_alloc = bump\r\n",
        ] {
            assert_eq!(reasons(source), [None], "{source:?}");
        }
        let both = "// mind: native_opt = full\n// mind: native_alloc = bump\n";
        assert_eq!(reasons(both), [None, None]);
    }

    #[test]
    fn each_other_form_has_its_reason() {
        for (source, reason) in [
            (
                "\n// mind: native_alloc = bump\n",
                "comment lines at the top",
            ),
            (
                "// a\n\n// mind: native_alloc = bump\n",
                "comment lines at the top",
            ),
            (
                "let a = 1\n// mind: native_alloc = bump\n",
                "comment lines at the top",
            ),
            ("  // mind: native_alloc = bump\n", "first column"),
            ("let a = 1 // mind: native_alloc = ret0\n", "first column"),
            ("// mind: native_alloc = bump \n", "blanks stand behind"),
            ("// mind: native_opt = full\t\r\n", "blanks stand behind"),
            ("// mind: native_alloc = bumb\n", "unknown"),
            ("// mind: native_alloc = bump\r x\n", "unknown"),
            ("//mind: native_alloc = bump\n", "unknown"),
            ("//  mind:native_opt=full\n", "unknown"),
            ("// a\n// mind: native_opt = full\n", "first line"),
        ] {
            let found = reasons(source);
            assert_eq!(found.len(), 1, "{source:?}");
            assert!(
                found[0].is_some_and(|r| r.contains(reason)),
                "{source:?}: {found:?}"
            );
        }
        let two = "// mind: native_alloc = ret0\n// mind: native_alloc = bump\n";
        assert!(matches!(reasons(two)[..], [Some(r), None] if r.contains("wins")));
    }

    #[test]
    fn a_text_that_is_no_such_comment_is_left_alone() {
        for source in [
            "let s = \"\n// mind: native_alloc = bump\n\"",
            "//     // mind: native_opt = full\n",
            "/// mind: x\n",
            "// the mind: x\n",
        ] {
            assert_eq!(reasons(source), [], "{source:?}");
        }
    }
}
