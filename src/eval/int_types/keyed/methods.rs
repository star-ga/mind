// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A method of a map or a set, by the one table of them (`map_methods`): the types that it takes
//! and gives, written for the lowering.
//!
//! A map keeps each value in a word of 64 bits. A float goes in as its bits and comes out as the
//! float, so the type of the map decides every read: the lowering gets the type of the receiver
//! beside it, whatever expression the receiver is, and refuses a read without one.

use super::super::decls::Declared;
use super::super::floats::whole_as_float;
use super::super::ty::{Ty, generic, is_float};
use super::super::{Engine, Typer};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::lower::map_methods::{self, Gives, Part};

const TO_WORD: &str = "__mind_f64_to_bits";
pub(in crate::eval::int_types) const TO_FLOAT: &str = "__mind_bits_to_f64";

/// What the word that a rewritten call gives is: a float, or the collection.
pub(in crate::eval::int_types) enum Word {
    Float(TypeAnn),
    Collection(TypeAnn),
}

/// The name and the type arguments of a map or a set, also behind a borrow.
fn keyed(of: &TypeAnn) -> Option<(&str, &[TypeAnn])> {
    match of {
        TypeAnn::Ref { target, .. } => keyed(target),
        TypeAnn::Generic { name, args }
            if name == "map" && args.len() == 2 || name == "set" && args.len() == 1 =>
        {
            Some((name, args))
        }
        _ => None,
    }
}

/// Has the float type `ty` 32 bits?
fn single(ty: &TypeAnn) -> bool {
    !matches!(ty, TypeAnn::ScalarF64) && !matches!(ty, TypeAnn::Named(name) if name == "f64")
}

fn call(node: &mut Node, callee: &str) {
    let span = node.span();
    let inner = std::mem::replace(node, Node::Lit(Literal::Int(0), span));
    *node = Node::Call {
        callee: callee.to_string(),
        args: vec![inner],
        span,
    };
}

impl Typer<'_> {
    /// `receiver.method(args)` on a map or a set of the type `owner`: its type, and what the word
    /// of the call is where that needs a form of its own (`keyed_result`). `None` leaves the call
    /// to the rules of every other method.
    pub(in crate::eval::int_types) fn keyed_method(
        &mut self,
        owner: &Ty,
        receiver: &mut Node,
        method: &str,
        args: &mut [Node],
        span: Span,
    ) -> Option<(Ty, Option<Word>)> {
        let Ty::Is(of) = owner else {
            return None;
        };
        let (kind, types) = keyed(of)?;
        let found = map_methods::method(kind, method)?;
        if found.added && map_methods::is_own(kind, method, args.len()) {
            return None;
        }
        // The evaluator has the older methods by the rules of every other one.
        if !found.added && self.engine != Engine::Lowering {
            return None;
        }
        let types: Vec<TypeAnn> = types.iter().map(|ty| self.decls.resolve(ty)).collect();
        let float = types.get(1).filter(|value| is_float(value)).cloned();
        let read = matches!(found.gives, Gives::Value | Gives::Keys | Gives::Values);
        if args.len() != found.takes.len() || !(found.added || read || float.is_some()) {
            return None;
        }
        let same = generic(kind, types.clone()).ann();
        for (arg, part) in args.iter_mut().zip(found.takes) {
            match (part, &float) {
                (Part::Key, _) => self.part(arg, &types[0]),
                (Part::Value, Some(place)) => self.word_of_float(arg, place),
                (Part::Value, None) => self.part(arg, &types[1]),
                (Part::Set, _) => self.part(arg, &same),
            }
        }
        // The receiver holds words: read again, the call gives one and is not written twice.
        let words = match &float {
            Some(_) => generic(kind, vec![types[0].clone(), TypeAnn::ScalarI64]).ann(),
            None => same.clone(),
        };
        if self.engine == Engine::Lowering {
            self.cast(receiver, &words);
        }
        let list = |of: &TypeAnn| {
            let ty = generic("array", vec![of.clone()]).ann();
            (Ty::Is(ty.clone()), Some(Word::Collection(ty)))
        };
        Some(match (found.gives, float) {
            (Gives::Values, Some(_)) => {
                self.decls.refuse(
                    span,
                    "`values` of a map with float values (no list of floats grows: read each one \
                     with `for k in m` and `m.get(k)`)",
                );
                (Ty::No, None)
            }
            (Gives::Value, Some(place)) => (Ty::Is(place.clone()), Some(Word::Float(place))),
            (Gives::Same, _) => (Ty::Is(same.clone()), Some(Word::Collection(same))),
            (Gives::Value, None) => {
                // A list or a map as the value: the next method reads its type.
                let list = matches!(&types[1], TypeAnn::Generic { name, .. }
                    if matches!(name.as_str(), "array" | "map" | "set"));
                let word = list.then(|| Word::Collection(types[1].clone()));
                (Ty::Is(types[1].clone()), word)
            }
            (Gives::Keys, _) => list(&types[0]),
            (Gives::Values, None) => list(&types[1]),
            (Gives::Number, _) => (Ty::Is(TypeAnn::ScalarI64), None),
        })
    }

    /// Give the word of the rewritten call `node` its type.
    pub(in crate::eval::int_types) fn keyed_result(&mut self, node: &mut Node, word: Option<Word>) {
        if self.engine != Engine::Lowering {
            return;
        }
        match word {
            Some(Word::Float(ty)) => {
                call(node, TO_FLOAT);
                self.changed = true;
                if single(&ty) {
                    self.cast(node, &ty);
                }
            }
            Some(Word::Collection(ty)) => self.cast(node, &ty),
            None => {}
        }
    }

    /// `value` goes into a word of a map whose values have the float type `place`.
    fn word_of_float(&mut self, value: &mut Node, place: &TypeAnn) {
        self.float_place(value, place);
        let written = matches!(value, Node::Call { callee, .. } if callee == TO_WORD);
        if self.engine != Engine::Lowering || written {
            return;
        }
        whole_as_float(value);
        if single(place) {
            // The word of an `f32` is that of its value: a constant is rounded first.
            self.cast(value, place);
            self.cast(value, &TypeAnn::ScalarF64);
        }
        call(value, TO_WORD);
        self.changed = true;
    }

    /// The values of a map literal in a place of the type `place`, a map with float values.
    pub(in crate::eval::int_types) fn float_entries(&mut self, value: &mut Node, place: &TypeAnn) {
        let Some(("map", [_, of])) = keyed(place) else {
            return;
        };
        let of = self.decls.resolve(of);
        if let (Node::MapLit { entries, .. }, true) = (value, is_float(&of)) {
            for (_, entry) in entries {
                self.word_of_float(entry, &of);
            }
        }
    }

    /// A function of `std.map` that is called by its name reads and writes words: a map with
    /// float values takes the methods only.
    pub(in crate::eval::int_types) fn refuse_float_words(
        &mut self,
        kind: &str,
        of: &[TypeAnn],
        found: &Declared,
        args: &[Node],
    ) {
        let value = of.get(1).map(|of| self.decls.resolve(of));
        let float = kind == "map" && value.is_some_and(|of| is_float(&of));
        if !float || found.owner.as_deref() != Some("std.map") {
            return;
        }
        let word = |ty: &TypeAnn| Ty::of(ty).int().is_some();
        let words = found.params.len() == 3 || found.ret.as_ref().is_some_and(word);
        let at = args.first().map(Node::span);
        if let (true, Some(at)) = (words, at) {
            self.decls.refuse(
                at,
                "function of std.map on a map with float values (write the method: `m.get(k)`, \
                 `m.insert(k, v)`, `m.len()`)",
            );
        }
    }
}
