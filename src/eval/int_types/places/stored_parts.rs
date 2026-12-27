// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A part of a list, a map or a set holds the number that a `let` of its type gives.
//!
//! A literal is read as it is written, so `[-1]` of `u32` read back as -1 and a map of `u8` kept
//! 300. The number is cut to the written type here, in each form that stores it. A value with a
//! type of its own is cut by [`Typer::part`]. A lookup cuts its key the same way, so that the
//! value that stored a key finds it.

use super::super::ty::{Int, Ty, int_of};
use super::super::{Declared, Engine, Typer};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::eval::declared_width::apply_narrow_kind;
use crate::opt::comptime::eval_const_i64;

/// The kind and the written type arguments of a `Vec`, a map or a set, also behind a borrow.
fn parts_of(of: &Ty) -> Option<(&str, &[TypeAnn])> {
    let Ty::Is(of) = of else {
        return None;
    };
    let mut ty = of;
    while let TypeAnn::Ref { target, .. } = ty {
        ty = target;
    }
    match ty {
        TypeAnn::Generic { name, args } => Some((name, args)),
        _ => None,
    }
}

/// The negative number is written as a negation: a negative literal word is a `u64`.
fn number(n: i64, span: Span) -> Node {
    let word = Node::Lit(Literal::Int(n.wrapping_abs()), span);
    if n < 0 {
        let operand = Box::new(word);
        return Node::Neg { operand, span };
    }
    word
}

impl Typer<'_> {
    /// `value`, made of literals, goes into a part of the type `place`: write the number that the
    /// type keeps. A form that is not folded here (an `if`, `~0`) is cast.
    pub(in super::super) fn cut_literals(&mut self, value: &mut Node, place: &TypeAnn) {
        let Some(Int::Narrow(kind) | Int::Half(kind)) = int_of(place) else {
            return;
        };
        let Some(n) = eval_const_i64(value) else {
            return self.cast(value, place);
        };
        let cut = apply_narrow_kind(n, kind);
        if cut != n {
            *value = number(cut, value.span());
            self.changed = true;
        }
    }

    /// `mindc test` keeps the numbers of a tensor literal as they are written: each constant is
    /// cut to the integer element `dtype`, as a build cuts it.
    pub(in super::super) fn cut_tensor(&mut self, value: &mut Node, dtype: &str) {
        let Node::ArrayLit { elements, .. } = value else {
            return;
        };
        if self.engine != Engine::Evaluator {
            return;
        }
        let of = TypeAnn::Named(dtype.to_string());
        for element in elements {
            if matches!(element, Node::ArrayLit { .. }) {
                self.cut_tensor(element, dtype);
            } else if eval_const_i64(element).is_some() {
                self.cut_literals(element, &of);
            }
        }
    }

    /// The elements of a set literal of the type `place`.
    pub(in super::super) fn set_elements(&mut self, value: &mut Node, place: &TypeAnn) {
        let (Node::SetLit { elements, .. }, TypeAnn::Generic { args, .. }) = (value, place) else {
            return;
        };
        let [of] = &args[..] else {
            return;
        };
        for element in elements {
            self.part(element, of);
        }
    }

    /// The keys and values that a method of a map or a set of the type `owner` takes.
    pub(in super::super) fn stored_by_method(
        &mut self,
        owner: &Ty,
        method: &str,
        args: &mut [Node],
    ) {
        let Some((kind, types)) = parts_of(owner) else {
            return;
        };
        match (kind, method, args, types) {
            ("map", "insert", [key, value], [of_key, of_value]) => {
                self.part(key, of_key);
                self.part(value, of_value);
            }
            ("map", "get" | "contains" | "contains_key" | "remove", [key], [of, _])
            | ("set", "insert" | "add" | "contains" | "remove", [key], [of]) => self.part(key, of),
            _ => {}
        }
    }

    /// The same for the call of `std` by name: `vec_push(v, x)`, `map_insert(m, k, x)`.
    pub(in super::super) fn stored_by_call(
        &mut self,
        found: &Declared,
        callee: &str,
        types: &[Ty],
        args: &mut [Node],
    ) {
        let Some((kind, of)) = types.first().and_then(parts_of) else {
            return;
        };
        let list = matches!(kind, "array" | "Vec");
        self.refuse_float_words(kind, of, found, args);
        let name = callee.rsplit(['.', ':']).next().unwrap_or(callee);
        match (found.owner.as_deref(), name, args, of) {
            (Some("std.vec"), "vec_push", [_, value], [of]) if list => self.part(value, of),
            (Some("std.vec"), "vec_set", [_, _, value], [of]) if list => self.part(value, of),
            (
                Some("std.map"),
                "map_insert" | "map_insert_str",
                [_, key, value],
                [of_key, of_value],
            ) => {
                self.part(key, of_key);
                self.part(value, of_value);
            }
            (Some("std.map"), "map_insert", [_, key, _], [of]) => self.part(key, of),
            (Some("std.map"), "map_get" | "map_contains_key", [_, key], [of, ..]) => {
                self.part(key, of)
            }
            _ => {}
        }
    }
}
