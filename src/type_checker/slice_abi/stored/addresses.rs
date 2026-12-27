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

use super::calls::{of_std, std_length};
use super::generic::function;
use super::kinds::{Kind, kind_of};
use super::types::{Ty, integer, is_float, is_raw};
use super::uses::place;
use super::{ELEMENT, PART, Stores, Want};
use crate::ast::{Literal, Node, Span, TypeAnn};
use crate::doc::render_type;
use crate::type_checker::{
    ENUM_VARIANTS, SCALAR_INTO_STRUCT_CODE, TYPE_ERR_CODE, enum_variants_of,
};

const OPERATOR_CODE: &str = "E2005";
const CAST_CODE: &str = "E2016";
const ARGUMENT: &str = "an argument";

/// No list has as many bytes: a user address of a 64-bit system has 47 bits.
const LARGEST_LENGTH: i128 = 1 << 47;

fn is_number(ty: &TypeAnn) -> bool {
    integer(ty).is_some() || is_float(ty) || *ty == TypeAnn::ScalarBool
}

/// Has a value of the type `ty` the 64 bits of an address?
fn is_word(ty: &TypeAnn) -> bool {
    integer(ty).is_some_and(|int| int.bits == 64)
}

fn known(ty: &Ty) -> Option<&TypeAnn> {
    match ty {
        Ty::Is(ty) | Ty::Free(ty) => Some(ty),
        _ => None,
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

/// Does the source call `node` by the name of a variant of some enum? A later use of the name
/// that holds it can give the type then.
fn names_a_variant(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => names_a_variant(inner),
        Node::Call { callee, .. } => {
            let of = |all: &Vec<String>| all.contains(callee);
            matches!(callee.as_str(), "Some" | "Ok" | "Err")
                || ENUM_VARIANTS.with(|t| t.borrow().as_ref().is_some_and(|t| t.values().any(of)))
        }
        _ => false,
    }
}

/// Does the source call `node` by the name of a variant of the type `ty`? With a function of that
/// name the type of the place decides.
fn names_variant(node: &Node, ty: &TypeAnn) -> bool {
    match (node, ty) {
        (Node::Paren(inner, _), ty) => names_variant(inner, ty),
        (Node::Call { callee, .. }, TypeAnn::Named(name)) => {
            enum_variants_of(name).is_some_and(|all| all.iter().any(|variant| variant == callee))
        }
        (Node::Call { callee, .. }, _) => matches!(callee.as_str(), "Some" | "Ok" | "Err"),
        _ => false,
    }
}

impl Stores<'_> {
    pub(super) fn held(&mut self, value: &Node) -> Held {
        if self.carries(value) || names_a_variant(value) {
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
    /// the program has filled, or a name of one of these?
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
            _ => false,
        }
    }

    /// The type of `node`, without its reports.
    fn quiet(&mut self, node: &Node) -> Ty {
        let reported = self.errs.len();
        let found = self.node(node, None).unmarked();
        self.errs.truncate(reported);
        found
    }

    /// Refuse `node` of the type `found` where it is an address in a place of a number, or a number
    /// in a place of an address. `true` when this value has its report.
    pub(super) fn crossed(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        if let TypeAnn::Ref { target, .. } = want.ty {
            return self.lent_as_float(node, found, target, want)
                || !is_float(target) && self.kinds_crossed(node, found, want);
        }
        self.kinds_crossed(node, found, want)
    }

    /// A borrow of a float is passed as that float: refuse a number of another type for it.
    fn lent_as_float(&mut self, node: &Node, found: &Ty, target: &TypeAnn, want: Want) -> bool {
        let lent = match node {
            Node::Ref { inner, .. } => self.quiet(inner),
            _ => found.clone(),
        };
        let of = match known(&lent) {
            Some(TypeAnn::Ref { target, .. }) => target,
            Some(ty) => ty,
            None => return false,
        };
        let same = render_type(of) == render_type(target);
        if !is_float(target) || !is_number(of) || same {
            return false;
        }
        let (to, of) = (render_type(target), render_type(of));
        let message = format!(
            "{} of type `&{to}` cannot hold a value of the type `{of}`; bind a `{to}` first, \
             `let x: {to} = (..) as {to};`, and pass `&x`",
            want.place
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        true
    }

    fn kinds_crossed(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        if is_number(want.ty) {
            let kind = known(found).and_then(|ty| kind_of(ty, self.fields));
            return match kind {
                Some(kind) => self.address_as_number(node, kind, want),
                None => self.variant_as_float(node, found, want),
            };
        }
        let Some(kind) = kind_of(want.ty, self.fields) else {
            return false;
        };
        let number = match found {
            Ty::Int | Ty::High | Ty::Float => true,
            found => known(found).is_some_and(is_number) || is_raw(node),
        };
        number && self.number_as_address(node, kind, want)
    }

    /// A variant without parts runs as an integer, and no conversion stands before a float place.
    fn variant_as_float(&mut self, node: &Node, found: &Ty, want: Want) -> bool {
        let of = known(found).and_then(|ty| match ty {
            TypeAnn::Named(name) => enum_variants_of(name).map(|_| name),
            _ => None,
        });
        let Some(of) = of.filter(|_| is_float(want.ty)) else {
            return false;
        };
        let ty = render_type(want.ty);
        let message = format!(
            "{} of type `{ty}` cannot hold a value of the enum `{of}`; write `(..) as {ty}` for \
             its number",
            want.place
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        true
    }

    fn address_as_number(&mut self, node: &Node, kind: Kind, want: Want) -> bool {
        // An element has a rule of its own (`types::fault`), and so have the others here: they are
        // no number types (`eval::string_equality::borders`).
        let judged = matches!(
            kind,
            Kind::Text | Kind::List | Kind::Map | Kind::Set | Kind::Bytes
        );
        let kept = is_word(want.ty)
            && (kind == Kind::Text || self.captured.uses.loaded.contains(&place(node.span())));
        if !judged || matches!(want.place, ELEMENT | PART) || kept {
            return false;
        }
        let message = format!(
            "{} of type `{}` cannot hold {}: its address would stand there, which differs from run \
             to run; {}",
            want.place,
            render_type(want.ty),
            kind.name(),
            kind.number()
        );
        self.report(message, node.span(), TYPE_ERR_CODE);
        true
    }

    /// A number for an `Option`, a tuple or an enum with parts is always a slip. For another type
    /// the number can be an address that the program keeps in an `i64`, so new memory in which
    /// nothing stands and a written number are refused; the flow of the addresses judges a written
    /// argument (`call_arity::address_flow`).
    fn number_as_address(&mut self, node: &Node, kind: Kind, want: Want) -> bool {
        if matches!(want.place, ELEMENT | PART) || names_variant(node, want.ty) {
            return false;
        }
        let raw = self.is_new_memory(node);
        let fixed = self.constant(node, 0).map(|constant| constant.number());
        // The null stands for "no value"; a list has -1 for a cleared one too.
        let written = fixed.is_some_and(|n| n != 0) && want.place != ARGUMENT;
        let slip = match kind {
            Kind::Sum | Kind::Tuple | Kind::Variant => fixed != Some(0),
            // A list has rules of its own for a written number and for new memory in a `let`.
            Kind::List => {
                raw && !(is_raw(node) && self.captured.uses.lets.contains(&place(node.span())))
            }
            Kind::Map | Kind::Set => raw,
            // The fixed form is the memory itself.
            Kind::Bytes => {
                let sized = render_type(want.ty).contains('[');
                raw && !sized || written
            }
            Kind::Text | Kind::Record => raw || written,
        };
        if !slip || self.carries(node) {
            return false;
        }
        let ty = render_type(want.ty);
        let message = format!(
            "{} of type `{ty}` cannot hold a number: it would be read as the address of {}; {}",
            want.place,
            kind.name(),
            kind.value(&ty, fixed.is_some())
        );
        let code = match kind {
            Kind::Record => SCALAR_INTO_STRUCT_CODE,
            _ => TYPE_ERR_CODE,
        };
        self.report(message, node.span(), code);
        true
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
            self.report(message, value.span(), TYPE_ERR_CODE);
        }
    }

    /// Refuse the cast of `expr`, a value of the type `found`, to the number type `to`. A record
    /// and the name of a text give their address as a number of 64 bits.
    pub(super) fn cast_address(&mut self, expr: &Node, found: &Ty, to: &TypeAnn, span: Span) {
        let kind = known(found).and_then(|ty| kind_of(ty, self.fields));
        let Some(kind) = kind.filter(|_| is_number(to)) else {
            return;
        };
        let mut value = expr;
        while let Node::Paren(inner, _) = value {
            value = inner;
        }
        let written = matches!(value, Node::Lit(Literal::Str(_), _));
        let kept = match kind {
            Kind::Text => !written,
            Kind::Record | Kind::Bytes => true,
            _ => false,
        };
        let null = self.captured.uses.null_casts.contains(&place(span));
        if (kept || null) && is_word(to) {
            return;
        }
        let message = format!(
            "there is no cast of {} to `{}`: it would give an address, which differs from run to \
             run; {}",
            kind.name(),
            render_type(to),
            kind.number()
        );
        self.report(message, span, CAST_CODE);
    }

    /// The condition of an `if`, a `while`, an `assert` or an arm: a text, a list, a map, a set or
    /// `bytes` is no `bool`, and its address is true for each value.
    pub(super) fn condition(&mut self, cond: &Node) {
        let found = self.node(cond, None);
        let kind = known(&found).and_then(|ty| kind_of(ty, self.fields));
        let write = match kind {
            Some(Kind::Text) => "`string_len(s) > 0`, or `s != 0` for the null",
            Some(Kind::List | Kind::Map | Kind::Set | Kind::Bytes) => "`v.len() > 0`",
            _ => return,
        };
        let name = kind.map_or("", Kind::name);
        let message = format!("a condition is a `bool`, and this is {name}: write {write}");
        self.report(message, cond.span(), TYPE_ERR_CODE);
    }

    /// Refuse the operator `symbol` at `span` on `bytes`: it would calculate with the address of the
    /// buffer. A comparison with the null, or with a bound that no length reaches, asks for the
    /// address and stays, and so does the address of a load, as in `__mind_load_i64(b + 8)`.
    pub(super) fn bytes_operand(&mut self, symbol: &str, span: Span, sides: &[(&Node, &Ty)]) {
        let compares = matches!(symbol, "==" | "!=" | "<" | "<=" | ">" | ">=");
        let null = compares
            && sides.iter().any(|(node, _)| {
                let fixed = self.constant(node, 0).map(|constant| constant.number());
                fixed.is_some_and(|n| n == 0 || n >= LARGEST_LENGTH)
            });
        let bytes = sides
            .iter()
            .find(|(_, ty)| known(ty).and_then(|ty| kind_of(ty, self.fields)) == Some(Kind::Bytes));
        let Some((node, _)) = bytes.filter(|_| !null && self.captured.loaded != Some(span)) else {
            return;
        };
        let message = format!(
            "the operator `{symbol}` does not take `bytes`: it would calculate with the address of \
             the buffer; read the elements, `b[i]`, and calculate with them"
        );
        self.report(message, node.span(), OPERATOR_CODE);
    }
}
