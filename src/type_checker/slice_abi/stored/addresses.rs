// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A number and an address are two kinds of value.
//!
//! A text, a record, a tuple, a list, a map, a set, `bytes`, an `Option`, a `Result` and an enum
//! with a value in a variant run as the address of their parts. In a place of a number the program
//! calculated with that address, which is another number in each run, and a number in a place of
//! such a type was followed as an address. Both are refused, and the text says the form to write.
//!
//! The library keeps an address in an `i64` on purpose (docs/errors.md). So a text and a record
//! stay in a place of 64 bits, and a number that a function of std or a load gives, or the address
//! of memory that the program has filled itself, stays in a place of a type that is an address.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

use super::super::call_signature;
use super::calls::{bare, of_std, std_length};
use super::generic::function;
use super::kinds::{Kind, kind_of};
use super::types::{Ty, integer, is_float, is_raw};
use super::uses::place;
use super::{ELEMENT, PART, Stores, TUPLE_PART, Want};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::diagnostics::{READ_AS_ADDRESS, judged};
use crate::doc::render_type;
use crate::type_checker::{SCALAR_INTO_STRUCT_CODE, TYPE_ERR_CODE, enum_variants_of};

const ARGUMENT: &str = "an argument";

pub(super) fn is_number(ty: &TypeAnn) -> bool {
    integer(ty).is_some() || is_float(ty) || *ty == TypeAnn::ScalarBool
}

/// Has a value of the type `ty` the 64 bits of an address?
pub(super) fn is_word(ty: &TypeAnn) -> bool {
    integer(ty).is_some_and(|int| int.bits == 64)
}

pub(super) fn known(ty: &Ty) -> Option<&TypeAnn> {
    match ty {
        Ty::Is(ty) | Ty::Free(ty) => Some(ty),
        _ => None,
    }
}

/// A value of another kind than its place.
pub(super) struct Slip {
    /// The value is surely wrong, or another one in each run (`diagnostics::judged`).
    pub(super) sure: bool,
    pub(super) message: String,
    pub(super) code: &'static str,
}

impl Slip {
    fn sure(message: String, code: &'static str) -> Self {
        Slip {
            sure: true,
            message,
            code,
        }
    }
}

/// Does the source write a number here: `5`, `-5`, `2 + 3`, `true`? No address of a value is
/// written, so such a number is surely wrong where one is followed. A program can compare a -1
/// that it wrote as a mark, so that one has a warning.
fn is_literal(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) | Node::Neg { operand: inner, .. } => is_literal(inner),
        Node::Binary { left, right, .. } => is_literal(left) && is_literal(right),
        Node::Lit(Literal::Ident(name), _) => matches!(name.as_str(), "true" | "false"),
        node => matches!(node, Node::Lit(Literal::Int(_), _)),
    }
}

/// What a name of a number holds.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Held {
    Number,
    /// New memory in which nothing stands yet.
    Raw,
    /// It can be the address of a value ([`Stores::carries`]).
    Address,
}

/// Has the program a function with the name of a variant of `ty`? Then the type of a place decides
/// what a call of that name means, and a name can hold the variant where a number is known of it.
fn beside_function(ty: &TypeAnn, span: Span) -> bool {
    let function = |name: &str| call_signature(name, span).is_some();
    match ty {
        TypeAnn::Ref { target, .. } => beside_function(target, span),
        TypeAnn::Named(name) => {
            enum_variants_of(name).is_some_and(|all| all.iter().any(|variant| function(variant)))
        }
        _ => ["Some", "Ok", "Err"].into_iter().any(function),
    }
}

impl Stores<'_> {
    pub(super) fn held(&mut self, value: &Node) -> Held {
        if self.carries(value) {
            Held::Address
        } else if self.is_new_memory(value) {
            Held::Raw
        } else {
            Held::Number
        }
    }

    fn is_new_memory(&self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.is_new_memory(inner),
            Node::Lit(Literal::Ident(name), _) => self
                .bound(name)
                .is_some_and(|bound| bound.held == Held::Raw),
            node => is_raw(node),
        }
    }

    /// Can the number `node` be the address of a value: what a function of std gives, memory that
    /// the program has filled, a value under a cast to 64 bits, or a name of one of these?
    pub(super) fn carries(&mut self, node: &Node) -> bool {
        match node {
            Node::Paren(inner, _) => self.carries(inner),
            Node::Lit(Literal::Ident(name), _) => {
                self.captured.uses.filled.contains(name)
                    || self
                        .bound(name)
                        .is_some_and(|bound| bound.held == Held::Address)
            }
            Node::Call { callee, span, .. } => {
                let own = self.captured.builders.contains(callee);
                own || of_std(callee, *span) && !std_length(callee, *span)
            }
            Node::MethodCall {
                receiver,
                method,
                span,
                ..
            } => {
                let of = self.quiet(receiver);
                function(&of, method).is_some_and(|name| of_std(&name, *span))
            }
            Node::As { expr, ty, .. } if is_word(ty) => {
                let of = self.quiet(expr);
                known(&of).is_some_and(|ty| kind_of(ty, self.fields).is_some())
            }
            _ => false,
        }
    }

    /// Refuse `node` of the type `found` behind the `in` of a `for` when it is a number: the loop
    /// would read it as the address of a list. A number that can be one is let through.
    pub(super) fn walks_a_number(&mut self, node: &Node, found: &Ty) {
        let ty = match found {
            Ty::Int | Ty::High => "i64".to_string(),
            Ty::Float => "f64".to_string(),
            found => match known(found).filter(|ty| is_number(ty)) {
                Some(ty) => render_type(ty),
                None => return,
            },
        };
        if self.carries(node) {
            return;
        }
        let written = self.src.get(node.span().start()..node.span().end());
        let name = |text: &&str| text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        let end = written.map(str::trim).filter(name).unwrap_or("n");
        let message = format!(
            "a `for` takes a list, a map, a set, a text or a range behind its `in`, and this is a \
             number of type `{ty}`: write `0..{end}` for the numbers from 0 up to it"
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
    }

    /// The type of `node`, without its reports.
    pub(super) fn quiet(&mut self, node: &Node) -> Ty {
        let reported = self.errs.len();
        let found = self.node(node, None).unmarked();
        self.errs.truncate(reported);
        found
    }

    /// What is wrong with `node` of the type `found` in its place: an address in a place of a
    /// number, a number in a place of an address, or a part that does not fit.
    pub(super) fn slip(&mut self, node: &Node, found: &Ty, want: Want) -> Option<Slip> {
        if let TypeAnn::Ref { target, .. } = want.ty {
            if is_float(target) {
                return self.lent_as_float(node, found, target, want);
            }
        }
        let crossed = self.crossed(node, found, want);
        crossed.or_else(|| self.part_fault(node, found, want))
    }

    /// Report `slip`, when there is one.
    pub(super) fn slipped(&mut self, slip: Option<Slip>, span: Span) {
        if let Some(slip) = slip {
            let (message, code) = judged(slip.sure, slip.message, slip.code);
            self.report(message, span, code);
        }
    }

    /// A borrow of a float is passed as that float: refuse a number of another type for it.
    fn lent_as_float(
        &mut self,
        node: &Node,
        found: &Ty,
        target: &TypeAnn,
        want: Want,
    ) -> Option<Slip> {
        let lent = match node {
            Node::Ref { inner, .. } => self.quiet(inner),
            _ => found.clone(),
        };
        let of = match known(&lent)? {
            TypeAnn::Ref { target, .. } => target,
            ty => ty,
        };
        let (to, from) = (render_type(target), render_type(of));
        let message = format!(
            "{} of type `&{to}` cannot hold a value of the type `{from}`; bind a `{to}` first, \
             `let x: {to} = (..) as {to};`, and pass `&x`",
            want.place
        );
        (is_number(of) && from != to).then(|| Slip::sure(message, TYPE_ERR_CODE))
    }

    fn crossed(&mut self, node: &Node, found: &Ty, want: Want) -> Option<Slip> {
        if is_number(want.ty) {
            let ty = known(found);
            return match ty.and_then(|ty| Some((kind_of(ty, self.fields)?, ty))) {
                Some((kind, ty)) => self.address_as_number(node, (kind, ty), want),
                None => self.variant_as_float(found, want),
            };
        }
        let kind = kind_of(want.ty, self.fields)?;
        let number = match found {
            Ty::Int | Ty::High | Ty::Float => true,
            found => known(found).is_some_and(is_number) || is_raw(node),
        };
        let slip = number.then(|| self.number_as_address(node, found, kind, want));
        slip.flatten()
    }

    /// A variant without parts runs as an integer, and no conversion stands before a float place.
    fn variant_as_float(&self, found: &Ty, want: Want) -> Option<Slip> {
        let of = known(found).and_then(|ty| match ty {
            TypeAnn::Named(name) => enum_variants_of(name).map(|_| name),
            _ => None,
        });
        let of = of.filter(|_| is_float(want.ty))?;
        let ty = render_type(want.ty);
        let message = format!(
            "{} of type `{ty}` cannot hold a value of the enum `{of}`; write `(..) as {ty}` for \
             its number",
            want.place
        );
        Some(Slip::sure(message, TYPE_ERR_CODE))
    }

    /// 64 bits keep an address whole, and a place of the type of the value reads it back: only an
    /// address that surely leaves the program is refused there.
    fn address_as_number(
        &self,
        node: &Node,
        (kind, ty): (Kind, &TypeAnn),
        want: Want,
    ) -> Option<Slip> {
        // An element has a rule of its own (`types::fault`), and so have the others here: they are
        // no number types (`eval::string_equality::borders`).
        let judged = matches!(
            kind,
            Kind::Text | Kind::List | Kind::Map | Kind::Set | Kind::Bytes
        );
        let word = is_word(want.ty);
        let at = node.span();
        let kept = word && (kind == Kind::Text || self.captured.uses.loaded.contains(&place(at)));
        if !judged || matches!(want.place, ELEMENT | PART) || kept {
            return None;
        }
        let (to, from) = (render_type(want.ty), render_type(ty));
        // The type of an empty list has a hole, and no program can write that.
        let write = match from.contains('?') {
            true => String::new(),
            false => format!(", or give the place the type `{from}`"),
        };
        let message = format!(
            "{} of type `{to}` gets the address of {} here, which differs from run to run; {}{write}",
            want.place,
            kind.name(),
            kind.number()
        );
        let sure = !word || self.captured.leaves.contains(&at.start());
        Some(Slip {
            sure,
            message,
            code: TYPE_ERR_CODE,
        })
    }

    /// A number in the place of an address. 64 bits can hold the address of such a value, so only
    /// a narrower number, or a written one that the program surely follows, is refused.
    fn number_as_address(
        &mut self,
        node: &Node,
        found: &Ty,
        kind: Kind,
        want: Want,
    ) -> Option<Slip> {
        if matches!(want.place, ELEMENT | PART) || beside_function(want.ty, node.span()) {
            return None;
        }
        let raw = self.is_new_memory(node);
        let fixed = self.constant(node, 0).map(|constant| constant.number());
        // The null stands for "no value"; a list has -1 for a cleared one too.
        let written = fixed.is_some_and(|n| n != 0);
        // The flow of the addresses judges a written argument of a function of the module
        // (`call_arity::address_flow`).
        let to_std = self.held.last() == Some(&bare(node).span());
        let written_here = written && (want.place != ARGUMENT || to_std);
        let narrow = fixed.is_none()
            && (*found == Ty::Float
                || known(found).is_some_and(|ty| is_number(ty) && !is_word(ty)));
        let list = matches!(kind, Kind::List | Kind::Map | Kind::Set);
        let slip = match kind {
            Kind::Sum | Kind::Tuple | Kind::Variant => fixed != Some(0),
            // A list has rules of its own for a written number and for new memory in a `let`.
            Kind::List => {
                let of_let = is_raw(node) && self.captured.uses.lets.contains(&place(node.span()));
                raw && !of_let || written_here && matches!(want.ty, TypeAnn::Array { .. })
            }
            Kind::Map | Kind::Set => raw,
            // The fixed form is the memory itself.
            Kind::Bytes => {
                let sized = render_type(want.ty).contains('[');
                raw && !sized || written_here
            }
            Kind::Text | Kind::Record => raw || written_here,
        };
        if !(slip || narrow && !list) || self.carries(node) {
            return None;
        }
        let ty = render_type(want.ty);
        let message = format!(
            "{} of type `{ty}`{READ_AS_ADDRESS}{}; {}",
            want.place,
            kind.name(),
            kind.value(&ty, fixed.is_some())
        );
        let code = match kind {
            // The rule of the elements has this code for a part of an element.
            Kind::Record if want.place != TUPLE_PART => SCALAR_INTO_STRUCT_CODE,
            _ => TYPE_ERR_CODE,
        };
        let at = place(node.span());
        let follows = self.captured.uses.follows.contains(&at);
        // No line reads the name, so no line follows the number.
        let unread = self.captured.uses.unread.contains(&at);
        let written = written && (follows || fixed != Some(-1) && is_literal(node));
        Some(Slip {
            // No build has a fixed array out of a number.
            sure: narrow || written && !unread || matches!(want.ty, TypeAnn::Array { .. }),
            message,
            code,
        })
    }

    /// Refuse `let v: array<T> = 0` for a name that no line gives a list: each read of it would
    /// follow the null.
    pub(super) fn never_a_list(&mut self, name: &str, ty: &TypeAnn, value: &Node, mutable: bool) {
        let list = matches!(
            kind_of(ty, self.fields),
            Some(Kind::List | Kind::Map | Kind::Set)
        );
        let mark = self.constant(value, 0).is_some_and(|c| c.marks_no_list());
        let followed = self.captured.uses.followed.contains(name);
        if list && mark && followed && !mutable && !self.assigned.contains(name) {
            let empty = match kind_of(ty, self.fields) {
                Some(Kind::List) => "[]",
                _ => "{}",
            };
            let message = format!(
                "variable `{name}` of type `{}` is a number here and never gets a list, a map or a \
                 set: write `{empty}` for an empty one",
                render_type(ty)
            );
            let sure = self.captured.uses.follows.contains(&place(value.span()));
            let (message, code) = judged(sure, message, TYPE_ERR_CODE);
            self.report(message, value.span(), code);
        }
    }
}
