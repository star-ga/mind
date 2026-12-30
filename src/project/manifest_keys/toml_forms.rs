// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! Where the TOML parser in use and TOML 1.0 disagree on a `Mind.toml`.
//!
//! A dotted key for a table that only a deeper `[header]` had made is allowed and the parser
//! refuses it: the text is then read with that section before the sections of its sub-tables,
//! which changes no value. A dotted key into a `[[header]]` list, and a `[header]` for a table
//! that a dotted key used, are forbidden and the parser takes them: they are read as before,
//! with one warning. `std.toml`'s `toml_read_manifest` follows the same rules.
//!
//! deferred: the two forbidden forms are to be refused — upgrade path: an error in 0.11.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use toml_edit::{ImDocument, Item, Table};

/// The text of the manifest at `path`, as it is to be parsed.
pub(in crate::project) fn text(path: &Path) -> io::Result<String> {
    let text = crate::fmt::replace::read_source(path)?;
    Ok(as_toml(&text, path).into_owned())
}

/// `text`, the manifest at `path`, as it is to be parsed: with its sections moved when only so
/// the parser takes it. Prints the one warning of a forbidden form.
pub(crate) fn as_toml<'a>(text: &'a str, path: &Path) -> Cow<'a, str> {
    let form = match ImDocument::parse(text) {
        Ok(doc) => forbidden(doc.as_table()),
        Err(_) => return moved(text).map_or(text.into(), Cow::Owned),
    };
    if let Some((at, key)) = form {
        static SEEN: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.insert(path.to_path_buf()) {
            crate::diagnostics::build_warnings::note();
            let line = text[..at].matches('\n').count() + 1;
            eprintln!(
                "mindc: warning: {}, line {line}: TOML 1.0 forbids this use of the key `{key}`; \
                 a manifest with it is refused from 0.11 on",
                path.display()
            );
        }
    }
    text.into()
}

/// The first forbidden form of an accepted document: its byte and the name of its key.
fn forbidden(root: &Table) -> Option<(usize, String)> {
    let mut heads = Vec::new();
    headers(root, 1, &mut heads);
    heads.sort_unstable();
    let mut found = None;
    values(root, &heads, &mut Vec::new(), &mut found);
    found
}

/// Where each `[header]` or `[[header]]` starts, and how many names it has.
fn headers(table: &Table, depth: usize, out: &mut Vec<(usize, usize)>) {
    for (_, item) in table.iter() {
        let (listed, tables) = match item {
            Item::Table(one) => (false, vec![one]),
            Item::ArrayOfTables(list) => (true, list.iter().collect()),
            _ => continue,
        };
        for one in tables {
            if listed || (!one.is_implicit() && !one.is_dotted()) {
                out.extend(one.span().map(|span| (span.start, depth)));
            }
            headers(one, depth + 1, out);
        }
    }
}

/// The tables above a value, each with its name and whether it is an element of a list.
type Above<'a> = Vec<(&'a str, &'a Table, bool)>;

/// Each table that the dotted part of a value's key goes through: a list element, or a table
/// that a header of its own defines, is forbidden there.
fn values<'a>(
    table: &'a Table,
    heads: &[(usize, usize)],
    above: &mut Above<'a>,
    found: &mut Option<(usize, String)>,
) {
    for (name, item) in table.iter() {
        let (listed, tables) = match item {
            Item::Table(one) => (false, vec![one]),
            Item::ArrayOfTables(list) => (true, list.iter().collect()),
            Item::Value(value) => {
                let Some(start) = value.span().map(|span| span.start) else {
                    continue;
                };
                // The names of the header that the value stands under.
                let before = heads.partition_point(|&(at, _)| at < start);
                let open = before.checked_sub(1).map_or(0, |last| heads[last].1);
                for &(name, table, listed) in above.iter().skip(open) {
                    let own = !table.is_implicit() && !table.is_dotted();
                    let at = match (listed, table.span()) {
                        (true, _) => start,
                        (false, Some(span)) if own => span.start,
                        _ => continue,
                    };
                    if found.as_ref().is_none_or(|(first, _)| at < *first) {
                        *found = Some((at, name.to_string()));
                    }
                }
                continue;
            }
            Item::None => continue,
        };
        for one in tables {
            above.push((name, one, listed));
            values(one, heads, above, found);
            above.pop();
        }
    }
}

/// `text` with each `[table]` section before the sections of its sub-tables, or `None` when the
/// parser does not take that either.
fn moved(text: &str) -> Option<String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let whole = |part: &str| ImDocument::parse(part).is_ok();
    // A section starts at a line that starts with `[` where the text before it is complete.
    let (mut cuts, mut last, mut at) = (vec![0], 0, 0);
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with('[') && at > last && whole(&text[last..at]) {
            cuts.push(at);
            last = at;
        }
        at += line.len();
    }
    cuts.push(text.len());
    let mut parts: Vec<_> = cuts
        .windows(2)
        .map(|w| section(&text[w[0]..w[1]]))
        .collect();
    for i in 0..parts.len() {
        let (name, listed, _) = &parts[i];
        if *listed || name.is_empty() {
            continue;
        }
        let mut to = i;
        for (k, (other, list, _)) in parts[..i].iter().enumerate().rev() {
            if *list && name.starts_with(other) {
                break; // never before the element that the section belongs to
            }
            if other.len() > name.len() && other.starts_with(name) {
                to = k;
            }
        }
        parts[to..=i].rotate_right(1);
    }
    let out: String = parts
        .iter()
        .flat_map(|&(_, _, part)| [part, if part.ends_with('\n') { "" } else { "\n" }])
        .collect();
    whole(&out).then_some(out)
}

/// The names of the header of a section (none before the first), whether it is `[[ ]]`, and
/// the section.
fn section(part: &str) -> (Vec<String>, bool, &str) {
    let head = part.lines().next().unwrap_or("").trim_start();
    let mut names = Vec::new();
    let parsed = head.starts_with('[').then(|| ImDocument::parse(head));
    if let Some(Ok(doc)) = &parsed {
        let mut at = Some(doc.as_table());
        while let Some((name, item)) = at.and_then(|table| table.iter().next()) {
            names.push(name.to_string());
            at = match item {
                Item::ArrayOfTables(list) => list.iter().next(),
                _ => item.as_table(),
            };
        }
    }
    (names, head.starts_with("[["), part)
}

#[cfg(test)]
mod tests {
    use super::{ImDocument, forbidden, moved};

    /// What mindc reads of `text`: the values as one TOML value, and the warning.
    fn read(text: &str) -> Option<(toml::Value, Option<(usize, String)>)> {
        let (text, form) = match ImDocument::parse(text) {
            Ok(doc) => (text.to_string(), forbidden(doc.as_table())),
            Err(_) => (moved(text)?, None),
        };
        let line = |at: usize| text[..at].matches('\n').count() + 1;
        let form = form.map(|(at, key)| (line(at), key));
        Some((toml::from_str(&text).expect("value"), form))
    }

    /// A document that TOML allows, and the same values written so that the parser takes them.
    const ALLOWED: [(&str, &str); 7] = [
        ("[x.a.b]\n[x]\na.c=1", "[x]\na.c=1\n[x.a.b]"),
        (
            "[[x.a.b]]\nk=1\n[x]\na.c=1\n[[x.a.b]]",
            "[x]\na.c=1\n[[x.a.b]]\nk=1\n[[x.a.b]]",
        ),
        (
            "[[q]]\n[q.x.a.b]\n[q.x]\nk.z=1\na.c=1\n[[q]]",
            "[[q]]\n[q.x]\nk.z=1\na.c=1\n[q.x.a.b]\n[[q]]",
        ),
        ("\u{feff}[x.a.b]\r\n[x]\r\na.c=1", "[x]\na.c=1\n[x.a.b]"),
        (
            "[x.a.b]\ns=\"\"\"\n[x]\n\"\"\"\n[x]\nl=[\n[1],\n]\na.c=1",
            "[x]\nl=[[1]]\na.c=1\n[x.a.b]\ns=\"[x]\\n\"",
        ),
        (
            "[x.\"a b\".c]\n[x]\n'a b'.d=1 # [x]",
            "[x]\n\"a b\".d=1\n[x.\"a b\".c]",
        ),
        (
            "[x.a.b.c]\n[x]\na.e=2\n[y.a.b]\n[y]\na.c=1",
            "[x]\na.e=2\n[x.a.b.c]\n[y]\na.c=1\n[y.a.b]",
        ),
    ];

    #[test]
    fn allowed_documents_are_read_with_their_values_and_no_warning() {
        for (text, plain) in ALLOWED {
            let want: toml::Value = toml::from_str(plain).expect(plain);
            assert_eq!(read(text), Some((want, None)), "{text:?}");
        }
        for text in [
            "[[x.a]]\nb.c=1\n[x.a.d]\n[[x.a]]\nb.c=2",
            "[x]\na.c.d=1\n[x.a.c.e]\n[x.a.f]",
            "[x.a.b]\n[x.a]\nk=1\n[x]\nj=1",
        ] {
            assert_eq!(read(text).map(|r| r.1), Some(None), "{text:?}");
        }
    }

    #[test]
    fn forbidden_forms_that_the_parser_takes_get_one_warning() {
        for (text, line, key) in [
            ("[[x.a]]\n[x]\na.b.c=1", 3, "a"),
            ("[x.a.b]\n[x]\na.c.d=1\n[x.a]\nk=2", 4, "a"),
            ("[x.a.b]\n[x]\n'a'.c.d={}\n[x.a]", 4, "a"),
            ("[x.a.b.c]\n[x]\na.b.d.e=1\n[x.a.b]", 4, "b"),
            ("[[p.q]]\n[p]\nq.r.s=1\n[[x.a]]\n[x]\na.b.c=1", 3, "q"),
            (
                "[x.a.b]\n[x]\na.c.d=1\n[x.a]\n[[y.q]]\n[y]\nq.r.s=1",
                4,
                "a",
            ),
        ] {
            let got = read(text).map(|r| r.1);
            assert_eq!(got, Some(Some((line, key.to_string()))), "{text:?}");
        }
    }

    #[test]
    fn the_other_documents_stay_refused() {
        for text in [
            "[x.a]\n[x]\na.c=1",
            "[x.a.b]\n[x]\na.c=1\n[x.a]",
            "[x.a.b]\n[x]\na=1",
            "[[x.a]]\n[x]\na.c=1",
            "[[x.a]]\n[x.y.z]\n[x]\na.b.c=1\ny.w=2",
            "[x.a.b]\n[x]\na.c=1\n[y.a.b]\n[y]\na.c.d=1\n[y.a]",
            "[x.a.b]\n[x]\na.c=1\n[x]",
            "[x.a.b]\n[x]\na.c=\n",
        ] {
            assert_eq!(read(text), None, "{text:?}");
        }
    }
}
