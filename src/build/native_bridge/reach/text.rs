// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The reader of a std text: its words, its functions, and a copy without some of them.
//!
//! Smallest repair in the host: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).
//!
//! The words are those of the lexer of the compiler (`nb_lex_main.mind`). A text with a form that
//! this reader does not know has no answer here, and the caller hands over the whole text.

use super::table;
use std::ops::Range;

/// A word, a number, a string literal, a character literal or one mark. No comment is one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Token<'t> {
    pub(super) at: usize,
    pub(super) text: &'t [u8],
}

impl Token<'_> {
    pub(super) fn is_word(&self) -> bool {
        self.text[0].is_ascii_alphabetic() || self.text[0] == b'_'
    }

    pub(super) fn is(&self, text: &str) -> bool {
        self.text == text.as_bytes()
    }

    pub(super) fn end(&self) -> usize {
        self.at + self.text.len()
    }
}

/// Where the run of letters, digits and `_` at `at` ends.
fn word_end(text: &[u8], at: usize) -> usize {
    let word = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
    at + text[at..].iter().take_while(|b| word(b)).count()
}

/// Where the string literal at `at` ends: on its line, with the escapes of the compiler.
fn string_end(text: &[u8], at: usize) -> Option<usize> {
    let mut end = at + 1;
    loop {
        match text.get(end)? {
            b'"' => return Some(end + 1),
            b'\\' if text.get(end + 1).is_some_and(|b| b"ntr0\\'\"".contains(b)) => end += 2,
            b'\\' | b'\n' => return None,
            _ => end += 1,
        }
    }
}

/// Where the character literal at `at` ends: `'x'` or `'\x'`.
fn character_end(text: &[u8], at: usize) -> Option<usize> {
    match text.get(at + 1..)? {
        [b'\\', _, b'\'', ..] => Some(at + 4),
        [b, b'\'', ..] if !b"'\\".contains(b) => Some(at + 3),
        _ => None,
    }
}

/// The tokens of `text`, or `None` when a literal has no end.
pub(super) fn tokens(text: &[u8]) -> Option<Vec<Token<'_>>> {
    let mut found = Vec::with_capacity(text.len() / 4);
    let mut at = 0;
    while let Some(&first) = text.get(at) {
        let end = match first {
            b' ' | b'\n' | b'\r' | b'\t' => {
                at += 1;
                continue;
            }
            b'/' if text.get(at + 1) == Some(&b'/') => {
                at += text[at..].iter().take_while(|b| **b != b'\n').count();
                continue;
            }
            b'"' => string_end(text, at)?,
            b'\'' => character_end(text, at)?,
            b if b.is_ascii_alphanumeric() || b == b'_' => word_end(text, at),
            _ => at + 1,
        };
        let text = &text[at..end];
        found.push(Token { at, text });
        at = end;
    }
    Some(found)
}

/// A function at the top of a std text, with the attributes and the `pub` in front of it.
#[derive(Debug)]
pub(super) struct Function<'t> {
    pub(super) name: &'t [u8],
    /// Its tokens.
    pub(super) tokens: Range<usize>,
    /// It is no candidate: the compiler reads it in each build (`table::FORMS`), or it does not begin
    /// a line, so that a word in front could belong to it.
    pub(super) stays: bool,
}

/// A std text that was read.
#[derive(Debug)]
pub(super) struct Text<'t> {
    source: &'t [u8],
    pub(super) tokens: Vec<Token<'t>>,
    pub(super) functions: Vec<Function<'t>>,
}

/// The place of the token that closes the `open` at `at`.
fn closing(tokens: &[Token], at: usize, open: &str, close: &str) -> Option<usize> {
    let mut depth = 0;
    for (place, token) in tokens.iter().enumerate().skip(at) {
        depth += usize::from(token.is(open));
        depth -= usize::from(token.is(close));
        if depth == 0 {
            return Some(place);
        }
    }
    None
}

/// The first token of the function whose word `fn` stands at `at`.
fn head(tokens: &[Token], at: usize) -> usize {
    let is = |place: usize, text: &str| tokens[place].is(text);
    let mut from = at - usize::from(at > 0 && is(at - 1, "pub"));
    while from > 0 && is(from - 1, "]") {
        let open = tokens[..from].iter().rposition(|t| t.is("["));
        match open.filter(|open| *open > 0 && is(open - 1, "#")) {
            Some(open) => from = open - 1,
            None => break,
        }
    }
    from
}

/// Does the compiler read the function whatever a program says? `after` are the tokens between the
/// parameters and the body, `inside` those from the `(` to the last `}`.
fn is_read(after: &[Token], body: &[Token], inside: &[Token]) -> bool {
    let large = |token: Option<&Token>| token.is_some_and(|t| t.text[0].is_ascii_uppercase());
    let arrow = matches!(after, [a, b, ..] if a.is("-") && b.is(">"));
    let one_word = arrow && after.len() == 3;
    let one_item = after.is_empty() || one_word || arrow && !body.iter().any(|t| t.is("{"));
    let form = |(at, token): (usize, &Token)| {
        let pointed = at > 0 && inside[at - 1].is("*");
        let next = inside.get(at + 1);
        let binds = token.is("let")
            && (next.is_some_and(|t| t.is("(")) || large(next) || large(inside.get(at + 2)));
        binds || !pointed && table::FORMS.iter().any(|form| token.is(form))
    };
    !one_item || inside.iter().enumerate().any(form)
}

impl<'t> Text<'t> {
    /// Read `source`, or `None` when a bracket or a literal of it has no end.
    pub(super) fn read(source: &'t [u8]) -> Option<Self> {
        let tokens = tokens(source)?;
        let mut functions = Vec::new();
        let mut at = 0;
        while at < tokens.len() {
            let name = tokens.get(at + 1..at + 3).filter(|_| tokens[at].is("fn"));
            let Some([name, _]) = name.filter(|name| name[0].is_word() && name[1].is("(")) else {
                at += 1;
                continue;
            };
            let to = closing(&tokens, at + 2, "(", ")")?;
            let ends = |t: &Token| t.is("{") || t.is(";") || t.is("fn");
            let open = to + 1 + tokens[to + 1..].iter().position(ends)?;
            if !tokens[open].is("{") {
                at = open;
                continue;
            }
            let last = closing(&tokens, open, "{", "}")?;
            let from = head(&tokens, at);
            let start = tokens[from].at;
            let (after, body) = (&tokens[to + 1..open], &tokens[open + 1..last]);
            functions.push(Function {
                name: name.text,
                tokens: from..last + 1,
                stays: start > 0 && source[start - 1] != b'\n'
                    || is_read(after, body, &tokens[at + 2..last + 1]),
            });
            at = last + 1;
        }
        Some(Self {
            source,
            tokens,
            functions,
        })
    }

    /// The text without the functions that `goes` names by their place. Blanks stand where one stood
    /// and no other byte moves, so each line, each column and each place is the old one.
    pub(super) fn without(&self, goes: impl Fn(usize) -> bool) -> Vec<u8> {
        let mut text = self.source.to_vec();
        let gone = self.functions.iter().enumerate();
        for (_, function) in gone.filter(|(at, _)| goes(*at)) {
            let tokens = &self.tokens[function.tokens.clone()];
            let bytes = tokens[0].at..tokens[tokens.len() - 1].end();
            let bytes = text[bytes].iter_mut();
            let bytes = bytes.filter(|b| !matches!(b, b'\n' | b'\r'));
            bytes.for_each(|b| *b = b' ');
        }
        text
    }
}
