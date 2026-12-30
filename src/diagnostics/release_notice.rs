// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The one warning for a form that builds in 0.10 and that release 0.11 refuses.

use std::collections::BTreeSet;
use std::sync::Mutex;

/// The release that refuses each form that [`warn`] names.
const REFUSED_IN: &str = "0.11";

/// Print one line on stderr, once in a run: what stands where, the release that refuses it, the code.
pub(crate) fn warn(area: &str, code: &str, what: &str) {
    static SEEN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());
    let text = line(area, code, what);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.contains(&text) {
        super::build_warnings::note();
        super::build_warnings::again(&format!("{text}\n"));
    } else {
        super::build_warnings::say(&text);
        seen.insert(text);
    }
}

/// The text of [`warn`].
fn line(area: &str, code: &str, what: &str) -> String {
    let shown = one_line(what);
    format!("warning[{area}]: {shown}; release {REFUSED_IN} refuses it ({code})")
}

/// `what` with each control character written as its escape, so it is one line.
pub(crate) fn one_line(what: &str) -> String {
    let mut shown = String::with_capacity(what.len());
    for c in what.chars() {
        match c {
            _ if c.is_control() => shown.extend(c.escape_default()),
            '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => shown.extend(c.escape_unicode()),
            _ => shown.push(c),
        }
    }
    shown
}

#[cfg(test)]
mod tests {
    use super::line;

    #[test]
    fn a_warning_is_one_line_with_its_place_release_and_code() {
        let text = line("deps", "deps.x", "a\nb\u{202E}c");
        assert_eq!(
            text,
            "warning[deps]: a\\nb\\u{202e}c; release 0.11 refuses it (deps.x)"
        );
    }
}
