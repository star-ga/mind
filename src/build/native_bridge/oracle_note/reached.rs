// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The std texts without the bodies of the functions that a program can not reach.
//!
//! A short way to the same hash: with a wrong list the hash is not the note, or the program calls a
//! function of `Short::gone`, and the whole std is read. So the list can be too short or too long
//! without a wrong verdict, and the words of a text are enough to find it.

use std::collections::{BTreeMap, BTreeSet};

use crate::parser::{Region, scan_regions};

/// A function at the left edge of a std text, with the attributes in front of it.
struct Function<'t> {
    name: &'t str,
    text: &'t str,
}

/// The std texts of [`shorten`].
pub(super) struct Short {
    /// For the hash: a plain `0` in the place of each function that goes. A pruned function leaves
    /// this value behind, so the hash stays, and nothing of it is parsed.
    pub(super) hashed: Vec<Vec<u8>>,
    /// For the compiler: an empty function in its place, and no comment. The compiler prunes it like
    /// the one with a body, so the code and the note stay, and each name of std is still taken.
    pub(super) compiled: Vec<Vec<u8>>,
    /// The functions that went.
    pub(super) gone: BTreeSet<String>,
    /// How many functions the program reaches by its words.
    pub(super) kept: usize,
}

/// `std` without the bodies of the functions that the text `program`, with the functions `own`, does
/// not reach.
pub(super) fn shorten(std: &[Vec<u8>], program: &[u8], own: &[String]) -> Option<Short> {
    let texts: Option<Vec<&str>> = std.iter().map(|t| std::str::from_utf8(t).ok()).collect();
    let texts = texts?;
    let functions: Vec<Vec<Function>> = texts.iter().map(|text| functions(text)).collect();
    let mut by_name: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for f in functions.iter().flatten() {
        by_name.entry(f.name).or_default().push(f.text);
    }
    // The program means its own function by such a name, so the body of the std one calls nothing.
    for name in own {
        if let Some(bodies) = by_name.get_mut(name.as_str()) {
            bodies.clear();
        }
    }
    let kept = reached(&by_name, std::str::from_utf8(program).ok()?);
    let gone = by_name.keys().filter(|name| !kept.contains(*name));
    let mut short = Short {
        hashed: Vec::new(),
        compiled: Vec::new(),
        gone: gone.map(|name| name.to_string()).collect(),
        kept: kept.len(),
    };
    for (text, functions) in texts.iter().zip(&functions) {
        let (mut hashed, mut compiled, mut at) = (String::new(), String::new(), 0);
        for f in functions.iter().filter(|f| !kept.contains(f.name)) {
            let from = f.text.as_ptr() as usize - text.as_ptr() as usize;
            hashed.extend([&text[at..from], "0\n"]);
            push_code(&mut compiled, &text[at..from]);
            compiled.extend(["fn ", f.name, "(){}\n"]);
            at = from + f.text.len();
        }
        hashed.push_str(&text[at..]);
        push_code(&mut compiled, &text[at..]);
        short.hashed.push(hashed.into_bytes());
        short.compiled.push(compiled.into_bytes());
    }
    Some(short)
}

/// The lines of `text` that are no comment at the left edge.
fn push_code(out: &mut String, text: &str) {
    out.extend(text.split_inclusive('\n').filter(|l| !l.starts_with("//")));
}

/// The names of the functions that `program` reaches. A method `v.push(x)` reaches each `_push`.
fn reached<'t>(by_name: &BTreeMap<&'t str, Vec<&'t str>>, program: &'t str) -> BTreeSet<&'t str> {
    let mut kept = BTreeSet::new();
    let mut todo = vec![program];
    while let Some(text) = todo.pop() {
        for (word, method) in code(text).into_iter().flat_map(words) {
            let ends = |name: &str| {
                let rest = name.strip_suffix(word);
                rest.is_some_and(|rest| rest.ends_with('_'))
            };
            let mut found: Vec<&str> = by_name
                .get_key_value(word)
                .map(|f| *f.0)
                .into_iter()
                .collect();
            if method {
                found.extend(by_name.keys().filter(|name| ends(name)));
            }
            for name in found {
                if kept.insert(name) {
                    todo.extend(&by_name[name]);
                }
            }
        }
    }
    kept
}

/// The parts of `text` between its comments, as the parser reads them: a comment calls nothing.
fn code(text: &str) -> Vec<&str> {
    let (mut parts, mut at) = (Vec::new(), 0);
    scan_regions(text.as_bytes(), |region| {
        if let Region::Comment(from, to) | Region::Range(from, to) = region {
            parts.push(&text[at..from]);
            at = to;
        }
    });
    parts.push(&text[at..]);
    parts
}

/// The words of `text`, and whether a `.` stands in front.
fn words(text: &str) -> impl Iterator<Item = (&str, bool)> {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let found = text.split(move |c| !is_word(c)).filter(|w| !w.is_empty());
    found.map(|word| {
        let at = word.as_ptr() as usize - text.as_ptr() as usize;
        (word, text[..at].ends_with('.'))
    })
}

fn functions(text: &str) -> Vec<Function<'_>> {
    let mut found = Vec::new();
    // The function that is open, and the attributes that wait for their item.
    let (mut open, mut attributes) = (None::<(usize, &str)>, None);
    let mut at = 0;
    for line in text.split_inclusive('\n') {
        let start = at;
        at += line.len();
        if line.starts_with("#[") {
            attributes.get_or_insert(start);
        } else if line.starts_with(|c: char| c.is_ascii_alphabetic()) {
            let begin = attributes.take().unwrap_or(start);
            close(text, open.take(), begin, &mut found);
            let head = line.strip_prefix("pub ").unwrap_or(line);
            let name = head.strip_prefix("fn ").and_then(|rest| words(rest).next());
            open = name.map(|(name, _)| (begin, name));
        }
    }
    close(text, open, text.len(), &mut found);
    found
}

fn close<'t>(
    text: &'t str,
    open: Option<(usize, &'t str)>,
    end: usize,
    found: &mut Vec<Function<'t>>,
) {
    if let Some((from, name)) = open {
        let text = &text[from..end];
        found.push(Function { name, text });
    }
}
