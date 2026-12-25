// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! An element, a key or a value of a collection of std beside a literal above the largest `i64`.
//!
//! std declares an `i64` for each of these words. A collection of `u64` or `usize` holds that
//! type. Where no declaration gives the type, the literal keeps its 64 bits. A collection of
//! another integer type keeps the low bits of the literal, as each other place of that type does.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::types::{Ty, element_of, integer};
use super::{Stores, Want};
use crate::ast::{Node, Span, TypeAnn};
use crate::eval::int_types::generics::HOLE;

/// Which word of a collection: the element of a list, or the key or value of a map.
#[derive(Clone, Copy)]
enum Word {
    Element,
    Key,
    Value,
}

/// The type of the word `word` of a collection of the type `ty`, when the type says one.
fn declared(ty: &TypeAnn, word: Word) -> Option<TypeAnn> {
    let found = match (word, ty) {
        (Word::Element, _) => element_of(ty),
        (_, TypeAnn::Generic { name, args }) if name.eq_ignore_ascii_case("map") => {
            args.get(usize::from(matches!(word, Word::Value))).cloned()
        }
        (Word::Key, TypeAnn::Generic { name, args }) if name.eq_ignore_ascii_case("set") => {
            args.first().cloned()
        }
        _ => None,
    };
    found.filter(|ty| !matches!(ty, TypeAnn::Named(name) if name == HOLE))
}

fn unsigned(ty: &TypeAnn) -> bool {
    integer(ty).is_some_and(|int| !int.signed && int.bits == 64)
}

fn declared_by(of: Option<&Ty>, word: Word) -> Option<TypeAnn> {
    match of? {
        Ty::Is(ty) | Ty::Free(ty) => declared(ty, word),
        _ => None,
    }
}

/// The element of a `Vec<u64>` or a `Vec<usize>` is that type, although std.vec declares an
/// `i64` for it.
pub(super) fn unsigned_element(vec: Option<&Ty>) -> Option<Ty> {
    let element = declared_by(vec, Word::Element).filter(unsigned)?;
    Some(Ty::Is(element))
}

impl Stores<'_> {
    /// The word that the argument `at` of the std function `callee` is.
    fn argument_word(&self, callee: &str, span: Span, at: usize) -> Option<Word> {
        let vec = |name| super::calls::std_vec(name, callee, span);
        let map = |name| super::calls::std_fn("std.map", name, callee, span);
        match at {
            1 if vec("vec_push") => Some(Word::Element),
            2 if vec("vec_set") => Some(Word::Element),
            1 if map("map_insert") => Some(Word::Key),
            2 if map("map_insert") => Some(Word::Value),
            1 if map("map_get") => Some(Word::Key),
            _ => None,
        }
    }

    /// Whether `callee` gives its first argument back with one more word in it. `vec_set` gives
    /// a status back.
    fn grows(&self, callee: &str, span: Span) -> bool {
        super::calls::std_vec("vec_push", callee, span)
            || super::calls::std_fn("std.map", "map_insert", callee, span)
    }

    /// The type that the parameter `at` has for `arg`, when a literal above the largest `i64`
    /// decides `arg`: the written type of the word, a `u64` when no declaration says one. The
    /// type of the collection is the one of the first argument `of`, else the one of the place
    /// `want` that takes the collection back.
    pub(super) fn large_word(
        &self,
        (callee, span, at): (&str, Span, usize),
        arg: &Node,
        of: Option<&Ty>,
        want: Option<Want>,
    ) -> Option<Ty> {
        let word = self.argument_word(callee, span, at)?;
        self.over(arg, 0)?;
        let written = declared_by(of, word).or_else(|| {
            let back = want.filter(|_| self.grows(callee, span))?;
            declared(back.ty, word)
        });
        match written {
            // Another integer type cuts the literal to its bits, with a warning.
            Some(ty) if integer(&ty).is_some() => Some(Ty::Is(ty)),
            Some(_) => None,
            None => Some(Ty::u64()),
        }
    }

    /// The written type of the collection, for a first argument that is itself such a call:
    /// the words that the inner call stores have the types of the same collection.
    pub(super) fn chained(
        &self,
        (callee, span, at): (&str, Span, usize),
        mut arg: &Node,
        want: Option<Want>,
    ) -> Option<Ty> {
        while let Node::Paren(inner, _) = arg {
            arg = inner;
        }
        let Node::Call {
            callee: inner,
            span: place,
            ..
        } = arg
        else {
            return None;
        };
        if at != 0 || !self.grows(callee, span) || !self.grows(inner, *place) {
            return None;
        }
        let ty = want?.ty;
        let signed = [Word::Element, Word::Key, Word::Value]
            .into_iter()
            .any(|word| declared(ty, word).is_some_and(|ty| !unsigned(&ty)));
        signed.then(|| Ty::Is(ty.clone()))
    }

    /// Note the read `callee` of the collection `of`. A literal above the largest `i64` may stand
    /// beside its value when the word is a `u64` or a `usize`, or no declaration says it. A word
    /// of a smaller type, and a byte of a text, fits a place of that type.
    pub(super) fn note_read(&mut self, callee: &str, span: Span, of: Option<&Ty>) {
        let map = |name| super::calls::std_fn("std.map", name, callee, span);
        let word = if super::calls::std_vec("vec_get", callee, span) {
            Word::Element
        } else if map("map_get") || map("map_value_at") {
            Word::Value
        } else if map("map_key_at") {
            Word::Key
        } else {
            if super::calls::std_fn("std.string", "string_get_byte", callee, span) {
                let byte = TypeAnn::Named("u8".to_string());
                self.small_reads.push((span, byte));
            }
            return;
        };
        let word = declared_by(of, word);
        if !callee.ends_with("_at") && word.as_ref().is_none_or(unsigned) {
            self.open_reads.push(span);
        }
        self.small_reads.extend(word.map(|ty| (span, ty)));
    }

    /// Whether `node` is a read of [`Stores::note_read`] whose value each place of the type `want`
    /// holds.
    pub(super) fn small_read(&self, node: &Node, want: &TypeAnn) -> bool {
        if let Node::Paren(inner, _) = node {
            return self.small_read(inner, want);
        }
        let fits = |ty| {
            integer(want)
                .zip(integer(ty))
                .is_some_and(|(a, b)| a.holds(b))
        };
        let mut reads = self.small_reads.iter();
        reads.any(|(span, ty)| *span == node.span() && fits(ty))
    }

    /// Whether `node` is a read that [`Stores::note_read`] has noted.
    pub(super) fn open_read(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.open_read(inner),
            _ => self.open_reads.contains(&node.span()),
        }
    }
}
