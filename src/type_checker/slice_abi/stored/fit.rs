// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Compare the type of a value with its place, and report one fault one time.

use super::super::{canonical, struct_field_types};
use super::addresses::Slip;
use super::foreign::C_ARGUMENT;
use super::shared::Report;
use super::static_call::{STATIC_ARGUMENT, VARIANT_FIELD};
use super::types::{self, COULD_CHANGE, Ty, fault, integer, is_list, is_raw};
use super::{ELEMENT, Stores, Want, shared};
use crate::ast::{Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::{
    Diagnostic, NARROWING_CODE, SIGN_CHANGE_CODE, Severity, Span as Place, VALUE_CHANGE_CODE,
    judged, only_warns,
};
use crate::doc::render_type;
use crate::type_checker::nerve_walk::any;
use crate::type_checker::{IntraSigGuard, TYPE_ERR_CODE, diag_from_span, intra_fn_sig};

/// Report each constant of `items` whose value does not fit its written type, and judge the
/// reports that wait for all functions of the file.
pub(crate) fn check_stored_consts(
    items: &[Node],
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Diagnostic>,
) {
    consts(items, src, file, errs);
    shared::judge(items, src, file, errs);
}

fn consts(items: &[Node], src: &str, file: Option<&str>, errs: &mut Vec<Diagnostic>) {
    // A function of the file stands before one of std with its name, also without `pub`.
    let of_file = items.iter().filter_map(|item| match item {
        Node::FnDef(fd, _) => Some((fd.name.clone(), intra_fn_sig(fd))),
        _ => None,
    });
    let calls = |node: &Node| matches!(node, Node::Call { .. });
    let called = (items.iter()).any(|item| matches!(item, Node::Const { .. }) && any(item, &calls));
    let _of_file = called.then(|| IntraSigGuard::install(of_file.collect()));
    let mut fields = None;
    for item in items {
        match item {
            Node::Const {
                ty: Some(ty),
                value,
                ..
            } => {
                let ty = canonical(ty);
                let mut stores = Stores {
                    fields: fields.get_or_insert_with(|| struct_field_types(items, None)),
                    captured: &mut Default::default(),
                    names: Default::default(),
                    assigned: Default::default(),
                    result: None,
                    open: Vec::new(),
                    lengths: Vec::new(),
                    open_reads: Vec::new(),
                    given: Vec::new(),
                    held: Vec::new(),
                    small_reads: Vec::new(),
                    counters: Vec::new(),
                    counted: false,
                    mixed: None,
                    widened: None,
                    src,
                    file,
                    errs: &mut *errs,
                };
                let place = "a constant";
                stores.node(value, Some(Want { ty: &ty, place }));
            }
            Node::Block { stmts, .. } => consts(stmts, src, file, errs),
            _ => {}
        }
    }
}

const LIST: &str = "a list";

/// The help of a text that an array of integers cannot take. It names one form, which builds.
const TEXT_ELEMENT_HELP: &str = "a list of texts says so where it is declared, as in \
     `let mut v: array<string> = []`";

fn at(diagnostic: &Diagnostic) -> Option<(usize, usize)> {
    diagnostic.span.as_ref().map(|at| (at.line, at.column))
}

/// How a message names a collection of the type `ty`. A set is stored as a map is, and a list in
/// another way: read as the other one it gives lengths and entries that are parts of addresses.
fn kind(ty: &TypeAnn) -> Option<&'static str> {
    match ty {
        TypeAnn::Array { .. } | TypeAnn::Slice { .. } => Some(LIST),
        TypeAnn::Generic { name, .. } => match name.as_str() {
            "array" | "Vec" => Some(LIST),
            "map" => Some("a map"),
            "set" => Some("a set"),
            _ => None,
        },
        _ => None,
    }
}

impl Stores<'_> {
    /// The words for a list where a map or a set is written, or for one of these where a list is.
    /// A type that is not known is no reason. `{}` and `map<K, V>.new()` are right as a list: their
    /// record starts with the one of an empty list.
    fn other_kind(&self, node: &Node, found: &Ty, want: &TypeAnn) -> Option<String> {
        let place = kind(want)?;
        let value = match (node, found) {
            (Node::MapLit { entries, .. }, _) if !entries.is_empty() => "a map",
            (Node::SetLit { .. }, _) => "a set",
            (Node::Call { callee, span, .. }, _) if self.makes_list(callee, *span) => LIST,
            (_, Ty::Is(ty)) => kind(ty)?,
            _ => return None,
        };
        let (empty, method) = match place {
            LIST => ("[]", "push"),
            "a map" => ("{}", "insert"),
            _ => ("{}", "add"),
        };
        ((place == LIST) != (value == LIST))
            .then(|| format!("{value}: write `{empty}` and `{method}` each entry"))
    }

    pub(super) fn fit(&mut self, node: &Node, found: Ty, want: Option<Want>) -> Ty {
        // The `i64` of a length is the word of std, not of the program: a narrower place warns.
        let length = self.lengths.last().is_some_and(|at| *at == node.span());
        let found = if length { found.free() } else { found };
        self.lost_status(node, &found);
        let Some(want) = want else {
            return found;
        };
        if let Some(words) = self.other_kind(node, &found, want.ty) {
            let to = render_type(want.ty);
            let message = format!("{} of type `{to}` cannot hold {words}", want.place);
            self.report(message, node.span(), TYPE_ERR_CODE);
            return found;
        }
        let slip = self.slip(node, &found, want);
        if let Some(Slip { sure: true, .. }) = slip {
            self.slipped(slip, node.span());
            return found;
        }
        let reported = self.errs.len();
        let found = self.fit_kind(node, found, want);
        // What the check cannot decide is said where no other rule says more.
        if self.errs.len() == reported {
            self.slipped(slip, node.span());
        }
        found
    }

    fn fit_kind(&mut self, node: &Node, found: Ty, want: Want) -> Ty {
        if self.other_map(node, &found, want) || self.list_fault(node, &found, want) {
            return found;
        }
        if self.steps(node, want.ty, true) {
            return found;
        }
        if self.literal_place(node, want.ty) {
            return found;
        }
        // The value of a constant decides for a narrower place only: a place of the same width
        // and the other sign keeps the warning of its type.
        let same = matches!(&found, Ty::Is(ty) | Ty::Free(ty)
            if integer(ty).zip(integer(want.ty)).is_some_and(|(a, b)| a.bits == b.bits));
        if !same && want.place != C_ARGUMENT && self.refuse_known(node, want) {
            return found;
        }
        self.warn_small(node, &found, want.ty);
        self.bits_store(node, &found, want.ty, want.place);
        if !same && self.constant_fits(node, want.ty) {
            return found;
        }
        // A length is never below zero, so each `u64` holds it, although its type is `i64`.
        let word = matches!(want.ty, TypeAnn::Named(name) if name == "u64");
        if word && self.lengths.contains(&node.span()) {
            return found;
        }
        if self.small_read(node, want.ty) {
            return found;
        }
        if let Some(mut words) = fault(want.ty, &found, want.place == ELEMENT, self.fields) {
            let by_type = matches!(words.code, SIGN_CHANGE_CODE | TYPE_ERR_CODE);
            if by_type && self.fits_as_known(node, want.ty) {
                return found;
            }
            // A C parameter gets the low bits of a value of any integer type: a warning for now.
            if want.place == C_ARGUMENT && matches!(words.code, TYPE_ERR_CODE | NARROWING_CODE) {
                (words.code, words.reason) = (VALUE_CHANGE_CODE, "a value could change");
            }
            let (at, to, from) = (want.place, render_type(want.ty), words.found);
            let message = if only_warns(words.code) {
                format!(
                    "{at} of type `{to}` takes this value of type `{from}`: {}; write `(..) as {to}`, \
                     a later release refuses it without the cast",
                    words.reason
                )
            } else {
                let text = format!(
                    "{at} of type `{to}` cannot hold this value of type `{from}`: {}",
                    words.reason
                );
                let waits =
                    words.reason == COULD_CHANGE && matches!(at, STATIC_ARGUMENT | VARIANT_FIELD);
                let (text, code) = judged(!waits, text, words.code);
                words.code = code;
                text
            };
            let text = at == ELEMENT && matches!(from.as_str(), "string" | "String");
            let reported = self.errs.len();
            self.report(message, node.span(), words.code);
            if let Some(new) = self.errs.get_mut(reported).filter(|_| text) {
                new.help = Some(TEXT_ELEMENT_HELP.to_string());
            }
        }
        found
    }

    /// A variable of a list type takes no raw address.
    pub(super) fn fit_list(&mut self, (name, mutable): (&str, bool), ty: &TypeAnn, value: &Node) {
        self.never_a_list(name, ty, value, mutable);
        if is_list(ty) && is_raw(value) {
            let message = format!(
                "variable `{name}` of type `{}` cannot hold the address of raw memory; make \
                 the list with a literal or `push`",
                render_type(ty)
            );
            shared::note(Report::Raw, value.span(), &message);
            self.report(message, value.span(), TYPE_ERR_CODE);
        }
    }

    /// Whether another rule has refused at the start of `span`: the first refusal counts.
    pub(super) fn reported(&self, span: Span) -> bool {
        if self.errs.is_empty() {
            return false;
        }
        let new = Place::from_offsets(self.src, span.start(), span.end(), self.file);
        self.errs.iter().any(|old| {
            let at = old.span.as_ref();
            !only_warns(old.code)
                && at.is_some_and(|at| (at.line, at.column) == (new.line, new.column))
        })
    }

    pub(super) fn report(&mut self, message: String, span: Span, code: &'static str) {
        if !self.reported(span) {
            let mut new = diag_from_span(self.src, self.file, message, span, code);
            if only_warns(code) {
                new.severity = Severity::Warning;
            }
            let twice = |old: &Diagnostic| old.message == new.message && at(old) == at(&new);
            if !self.errs.iter().any(twice) {
                self.errs.push(new);
            }
        }
    }

    pub(super) fn store(&mut self, value: &Node, target: Option<Ty>, place: &'static str) -> Ty {
        let want = match &target {
            Some(Ty::Is(ty)) => Some(Want { ty, place }),
            _ => None,
        };
        self.node(value, want)
    }

    /// The arms of a `match` of `read`, a value of the type `of`, whose bodies go to `want`.
    pub(super) fn arms(
        &mut self,
        arms: &[MatchArm],
        (read, of): (&Node, &Ty),
        want: Option<Want>,
    ) -> Ty {
        let mut value = Ty::Never;
        let whole = self.whole(read, of);
        for arm in arms {
            let mark = self.names.len();
            let mut literals = Vec::new();
            types::pattern(&arm.pattern, of.clone(), &mut |leaf, ty| match leaf {
                Pattern::Ident(name) if ty == Ty::Int => self.bind(name, ty.counted(), false),
                Pattern::Ident(name) => self.bind(name, ty, false),
                Pattern::Literal(Literal::Int(word)) => literals.push((*word, ty)),
                _ => {}
            });
            if let Some(whole) = &whole {
                literals = self.whole_pattern(&arm.pattern, whole);
            }
            self.wide_pattern(arm, &literals, self.open_read(read));
            if let Some(guard) = &arm.guard {
                self.condition(guard);
            }
            let body = self.node(&arm.body, want);
            value = self.either(read, value, body);
            self.names.truncate(mark);
        }
        value
    }
}
