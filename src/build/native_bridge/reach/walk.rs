// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which functions of std a program can reach, by the names in its text.
//!
//! Smallest repair in the host: the reader of reach in the self-hosted front end replaces it (`examples/mindc_mind/nb_std_trim.mind`).
//!
//! The rule is wider than the trim of the compiler: one word with the name of a function, in any role,
//! keeps the function and all that its text names. A name that can mean more than one function, or that
//! the walk can not read, keeps the whole module of each function that it can mean.

use super::table;
use super::text::{Text, Token};
use std::collections::HashMap;

struct Walk<'a, 't> {
    modules: &'a [&'a str],
    texts: &'a [Text<'t>],
    by_name: HashMap<&'t [u8], Vec<(usize, usize)>>,
    kept: Vec<Vec<bool>>,
    todo: Vec<(usize, usize)>,
}

/// For each function of each text of the `modules`: does it stay for `program`? A module that is
/// `whole` stays as it is.
pub(super) fn kept(
    modules: &[&str],
    texts: &[Text],
    whole: &[usize],
    program: &[Token],
) -> Vec<Vec<bool>> {
    let mut by_name: HashMap<_, Vec<_>> = HashMap::new();
    for (module, text) in texts.iter().enumerate() {
        for (at, function) in text.functions.iter().enumerate() {
            by_name.entry(function.name).or_default().push((module, at));
        }
    }
    let none = |text: &Text| vec![false; text.functions.len()];
    let mut walk = Walk {
        modules,
        texts,
        by_name,
        kept: texts.iter().map(none).collect(),
        todo: Vec::new(),
    };
    whole.iter().for_each(|module| walk.module(*module));
    table::own_calls().for_each(|name| walk.name(name.as_bytes()));
    for (module, text) in texts.iter().enumerate() {
        let mut at = 0;
        for (place, function) in text.functions.iter().enumerate() {
            walk.outside(&text.tokens[at..function.tokens.start]);
            at = function.tokens.end;
            if function.stays {
                walk.keep(module, place);
            }
        }
        walk.outside(&text.tokens[at..]);
    }
    walk.read(program);
    while let Some((module, at)) = walk.todo.pop() {
        let text = &texts[module];
        walk.read(&text.tokens[text.functions[at].tokens.clone()]);
    }
    walk.kept
}

/// Has the lexer of the compiler a meaning for the mark `b`? A word that touches another one is a
/// piece of a name that the walk can not read.
fn is_known(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b" \n\r\t_()[]{}<>,;:.=+-*/%&|^!?~#\"'".contains(&b)
}

impl<'t> Walk<'_, 't> {
    fn keep(&mut self, module: usize, at: usize) {
        if !std::mem::replace(&mut self.kept[module][at], true) {
            self.todo.push((module, at));
        }
    }

    fn module(&mut self, module: usize) {
        (0..self.texts[module].functions.len()).for_each(|at| self.keep(module, at));
    }

    /// The word `name`: each function of that name, and with more than one of them each module.
    fn name(&mut self, name: &[u8]) {
        match self.by_name.get(name).map(Vec::as_slice) {
            None => {}
            Some(&[(module, at)]) => self.keep(module, at),
            Some(many) => {
                let many = many.to_vec();
                many.iter().for_each(|(module, _)| self.module(*module));
            }
        }
    }

    /// The whole module of each function that `can` be meant.
    fn modules_with(&mut self, can: impl Fn(&[u8]) -> bool) {
        for (module, text) in self.texts.iter().enumerate() {
            if text.functions.iter().any(|function| can(function.name)) {
                self.module(module);
            }
        }
    }

    /// The module that `word` names, if there is one.
    fn module_of(&mut self, word: &[u8]) {
        let place = self.modules.iter().position(|m| m.as_bytes() == word);
        place.into_iter().for_each(|module| self.module(module));
    }

    /// The text of std between two functions. An import names modules there, no functions.
    fn outside(&mut self, tokens: &[Token]) {
        let mut rest = tokens;
        while let Some(at) = rest.iter().position(|t| t.is("import") || t.is("use")) {
            self.read(&rest[..at]);
            let ends = |t: &Token| t.is(";") || t.is("{") || t.is("fn");
            let end = rest[at..].iter().position(ends);
            rest = &rest[end.map_or(rest.len(), |end| at + end)..];
        }
        self.read(rest);
    }

    /// Each name of `tokens`.
    fn read(&mut self, tokens: &[Token]) {
        let mut attribute = false;
        for (at, token) in tokens.iter().enumerate() {
            let is = |place: Option<usize>, mark: &str| {
                place
                    .and_then(|p| tokens.get(p))
                    .is_some_and(|t| t.is(mark))
            };
            let before = |n: usize| at.checked_sub(n);
            attribute = attribute && !token.is("]") || token.is("#") && is(Some(at + 1), "[");
            if attribute && token.text[0] == b'"' {
                self.in_a_string(token.text);
            }
            if !token.is_word() {
                continue;
            }
            self.name(token.text);
            let path = is(before(1), ":") && is(before(2), ":")
                || is(Some(at + 1), ":") && is(Some(at + 2), ":");
            let member = is(before(1), ".") && !is(before(2), ".") && is(Some(at + 1), "(");
            if path {
                self.module_of(token.text);
            }
            if member {
                before(2)
                    .into_iter()
                    .for_each(|p| self.module_of(tokens[p].text));
            }
            if path || member && !table::is_own_method(token.text) {
                self.qualified(token.text);
            }
            let touches = |other: Option<usize>| {
                let other = other.and_then(|p| tokens.get(p));
                other.is_some_and(|o| {
                    !is_known(o.text[0]) && (o.end() == token.at || o.at == token.end())
                })
            };
            if touches(before(1)) || touches(Some(at + 1)) {
                let piece = token.text;
                self.modules_with(|name| name.starts_with(piece) || name.ends_with(piece));
            }
        }
    }

    /// `x.WORD(` or `x::WORD`: the function WORD, or a function `TYPE_WORD`.
    fn qualified(&mut self, word: &[u8]) {
        self.modules_with(|name| {
            let rest = name.strip_suffix(word);
            rest.is_some_and(|rest| rest.is_empty() || rest.ends_with(b"_"))
        });
    }

    /// A string in an attribute can name a function.
    fn in_a_string(&mut self, text: &[u8]) {
        for word in text.split(|b| !b.is_ascii_alphanumeric() && *b != b'_') {
            if !word.is_empty() {
                self.qualified(word);
            }
        }
    }
}
