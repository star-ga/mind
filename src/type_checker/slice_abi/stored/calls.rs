// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The values that go into a call, a payload or a map.

use super::super::aliases::foreign_params;
use super::super::call_signature;
use super::generic::{function, instance, sum};
use super::types::{Ty, qualified, variant_types};
use super::words::unsigned_element;
use super::{ELEMENT, PART, Stores, Want};
use crate::ast::{Node, Span, TypeAnn};
use crate::diagnostics::NARROWING_CODE;
use crate::type_checker::receiver_types::std_beside_own;

/// The words for a text that a call of std stores where the element or the key is an `i64`.
const HELD_TEXT: &str = "expected a number in this collection, and this is a string: the place \
    holds the handle of the text, not the number that is written in it";
const HELD_HELP: &str = "read the text back with `x as string`; for the number that is written \
    in it use `big_to_i64(big_parse(s).value)` from std.bignum and std.bignum_text";

/// The payload that the variant `variant` of the prelude takes in a place of the type `want`.
fn prelude_payload(want: &TypeAnn, variant: &str) -> Option<TypeAnn> {
    let TypeAnn::Generic { name, args } = want else {
        return None;
    };
    match (name.as_str(), variant) {
        ("Option", "Some") | ("Result", "Ok") => args.first().cloned(),
        ("Result", "Err") => args.get(1).cloned(),
        _ => None,
    }
}

/// The module of the function `callee` at `span`; `None` for a function of this file.
#[cfg(feature = "cross-module-imports")]
fn owner(callee: &str, span: Span) -> Option<String> {
    use crate::project::active_module_table::lookup_visible_fn_owned;
    use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
    use crate::type_checker::intra_lookup_fn;
    match lookup_qualified_fn(span, callee) {
        QualifiedFn::Found(owner, _) => Some(owner),
        QualifiedFn::Missing => None,
        QualifiedFn::Bare if intra_lookup_fn(callee).is_some() => None,
        QualifiedFn::Bare => {
            let here = crate::qualified_enums::current_module_path();
            lookup_visible_fn_owned(here.as_deref(), callee).and_then(|(owner, _)| owner)
        }
    }
}

#[cfg(not(feature = "cross-module-imports"))]
fn owner(_callee: &str, _span: Span) -> Option<String> {
    None
}

/// Whether `callee` at `span` is the function `name` of the module `module` of std, and no
/// function of the program that has its name.
pub(super) fn std_fn(module: &str, name: &str, callee: &str, span: Span) -> bool {
    callee == name && owner(callee, span).is_some_and(|owner| owner == module)
}

/// Whether `callee` at `span` is a function of std.
pub(super) fn of_std(callee: &str, span: Span) -> bool {
    owner(callee, span).is_some_and(|owner| owner.starts_with("std."))
}

pub(super) fn std_vec(name: &str, callee: &str, span: Span) -> bool {
    std_fn("std.vec", name, callee, span)
}

/// `node` without its parentheses.
pub(super) fn bare(node: &Node) -> &Node {
    match node {
        Node::Paren(inner, _) => bare(inner),
        _ => node,
    }
}

/// Whether `callee` gives the length of a list, a text or a map of std.
pub(super) fn std_length(callee: &str, span: Span) -> bool {
    let of = |module, name| std_fn(module, name, callee, span);
    of("std.vec", "vec_len") || of("std.string", "string_len") || of("std.map", "map_len")
}

impl Stores<'_> {
    /// Whether the call makes an empty list: `array<T>.new()` is the call of `vec_new`. Without the
    /// declarations of std that name has no signature, and no function of the program has it.
    pub(super) fn makes_list(&self, callee: &str, span: Span) -> bool {
        let new = "vec_new";
        let runtime =
            || call_signature(new, span).is_none() && foreign_params(new, false).is_none();
        callee == new && self.bound(new).is_none() && (std_vec(new, callee, span) || runtime())
    }

    /// Warn for a text given to the std function `callee` as an element or a key that the
    /// collection of its first argument, of the type `of`, declares `i64`. The free forms pass
    /// it through an `i64` parameter, which takes the handle of a text.
    fn warn_text(
        &mut self,
        callee: &str,
        span: Span,
        (of, at): (Option<&Ty>, usize),
        (arg, found): (&Node, &Ty),
    ) {
        let text =
            matches!(found, Ty::Is(TypeAnn::Named(name)) if name.eq_ignore_ascii_case("string"));
        let Some(of) = of.filter(|_| text) else {
            return;
        };
        let held = match at {
            1 if std_vec("vec_push", callee, span) => Some(of.element()),
            2 if std_vec("vec_set", callee, span) => Some(of.element()),
            1 | 2 if std_fn("std.map", "map_insert", callee, span) => {
                declared_at(of, "map", at - 1)
            }
            _ => None,
        };
        if held == Some(Ty::Is(TypeAnn::ScalarI64)) {
            let reported = self.errs.len();
            self.report(HELD_TEXT.to_string(), arg.span(), NARROWING_CODE);
            if let Some(new) = self.errs.get_mut(reported) {
                new.help = Some(HELD_HELP.to_string());
            }
        }
    }

    /// Warn for a number that does not fit the part that `vec_push`, `vec_set` or `map_insert` of
    /// std stores it in; the first argument of the call is the collection.
    fn warn_stored(
        &mut self,
        callee: &str,
        span: Span,
        (of, at): (Option<&Ty>, usize),
        arg: (&Node, &Ty),
    ) {
        let list = |name, value| at == value && std_vec(name, callee, span);
        if list("vec_push", 1) || list("vec_set", 2) {
            self.warn_part(of, ("array", 0), arg);
            self.warn_part(of, ("Vec", 0), arg);
        } else if at > 0 && std_fn("std.map", "map_insert", callee, span) {
            self.warn_part(of, ("map", at - 1), arg);
            if at == 1 {
                self.warn_part(of, ("set", 0), arg);
            }
        } else if at == 1 && std_fn("std.map", "map_get", callee, span) {
            of.into_iter().for_each(|of| self.literal_key(of, arg.0));
        }
    }

    pub(super) fn call(
        &mut self,
        callee: &str,
        args: &[Node],
        span: Span,
        want: Option<Want>,
    ) -> Ty {
        // A name in scope is a closure, not the function of the same name in no module.
        let hidden = self.bound(callee).is_some() && qualified(callee, span).is_none();
        let found = (!hidden).then(|| call_signature(callee, span)).flatten();
        let known = found.is_some();
        let (params, ret) = match found {
            Some((params, ret)) => (params, ret.map_or(Ty::Unknown, Ty::Is)),
            None => {
                let (params, ret) = variant_types(callee).unwrap_or((Vec::new(), Ty::Unknown));
                let payload = want.and_then(|want| prelude_payload(want.ty, callee));
                (payload.map_or(params, |ty| vec![ty]), ret)
            }
        };
        if !hidden && qualified(callee, span).is_none() {
            if let Some(ty) = self.foreign(callee, known, args) {
                return ty;
            }
        }
        if !hidden && std_length(callee, span) {
            self.lengths.push(span);
        }
        if callee.starts_with("__mind_load_") || callee.starts_with("__mind_store_") {
            self.captured.loaded = args.first().map(Node::span);
        }
        let fits = params.len() == args.len();
        // std holds a text, a record or a list in an `i64` parameter.
        let words = !hidden && of_std(callee, span);
        let mut types = Vec::with_capacity(args.len());
        for (at, arg) in args.iter().enumerate() {
            let ty = params.get(at).filter(|_| fits).cloned().map(Ty::Is);
            let call = (callee, span, at);
            let word = (!hidden)
                .then(|| self.large_word(call, arg, types.first(), want))
                .flatten();
            let back = (!hidden).then(|| self.chained(call, arg, want)).flatten();
            let ty = word.or(back).or(ty);
            let param = ty.clone();
            if !known {
                self.narrow_payload(callee, at, arg, ty.as_ref().unwrap_or(&Ty::Unknown));
            }
            let element = want.is_some_and(|want| want.place == ELEMENT);
            let part = element && matches!(callee, "Some" | "Ok" | "Err");
            let outer = self.held.len();
            self.held.extend(words.then(|| bare(arg).span()));
            let found = self.store(arg, ty, if part { PART } else { "an argument" });
            self.held.truncate(outer);
            if !hidden {
                let whole = types.first().and_then(|of| self.whole(&args[0], of));
                let of = whole.as_ref().or(types.first());
                self.warn_stored(callee, span, (of, at), (arg, &found));
                self.warn_text(callee, span, (types.first(), at), (arg, &found));
                if at == 1 {
                    self.named_key((callee, span), types.first(), (arg, &found));
                }
            }
            if known || matches!(callee, "Some" | "Ok" | "Err") {
                let param = param.as_ref().and_then(|ty| match ty {
                    Ty::Is(ty) => Some(ty),
                    _ => None,
                });
                self.wide_argument(arg, &found, param);
            }
            types.push(found);
        }
        // `vec_push` gives the same `Vec`, so a name that holds its result keeps the element.
        let get = !hidden && std_vec("vec_get", callee, span);
        let push = !hidden && std_vec("vec_push", callee, span);
        if !hidden {
            self.note_read(callee, span, types.first());
        }
        if let Some(word) = unsigned_element(types.first().filter(|_| get || push)) {
            return if get { word } else { types.swap_remove(0) };
        }
        if !hidden && !known {
            if let Some(number) = self.number_result(callee, (args, &types), want) {
                return number;
            }
        }
        match (callee, &types[..]) {
            ("Some" | "Ok" | "Err", [part]) => sum(callee, part),
            _ => instance(ret, &params, &types, self.fields),
        }
    }

    /// `of[index] = value`: an element of an array, or a key and a value of a map.
    pub(super) fn index_store(&mut self, receiver: &Node, index: &Node, value: &Node) {
        let of = self.node(receiver, None);
        let of = self.whole(receiver, &of).unwrap_or(of);
        self.store(index, declared_at(&of, "map", 0), ELEMENT);
        self.literal_key(&of, index);
        let held = declared_at(&of, "map", 1).unwrap_or_else(|| of.element());
        let found = self.store(value, Some(held), ELEMENT);
        self.warn_part(Some(&of), ("map", 1), (value, &found));
    }

    /// `receiver.method(args)`: a method of the program is the function `{type}_{method}`, with the
    /// receiver as its first argument.
    pub(super) fn method(
        &mut self,
        receiver: &Node,
        method: &str,
        args: &[Node],
        span: Span,
    ) -> Ty {
        if let Some(result) = self.static_call((receiver, method), args, span) {
            return result;
        }
        let of = self.node(receiver, None).unmarked();
        if let Some(found) = self.keyed(&of, method, args, span) {
            return found;
        }
        let name = function(&of, method).unwrap_or_default();
        // The signature of a function of this file says nothing where the method of std runs.
        let std = matches!(&of, Ty::Is(TypeAnn::Named(of)) if std_beside_own(of, method, &name));
        let known = call_signature(&name, span).filter(|_| !std);
        if let Some((params, ret)) = known.filter(|(params, _)| params.len() == args.len() + 1) {
            if std_length(&name, span) {
                self.lengths.push(span);
            }
            self.note_read(&name, span, Some(&of));
            let mut types = vec![of];
            for (param, arg) in params[1..].iter().zip(args) {
                types.push(self.store(arg, Some(Ty::Is(param.clone())), "an argument"));
            }
            return instance(
                ret.map_or(Ty::Unknown, Ty::Is),
                &params,
                &types,
                self.fields,
            );
        }
        let whole = self.whole(receiver, &of).unwrap_or_else(|| of.clone());
        for (at, arg) in args.iter().enumerate() {
            let (target, place) = match (method, args.len(), at) {
                ("push", 1, 0) | ("set", 2, 1) => (Some(whole.element()), ELEMENT),
                ("unwrap_or", 1, 0) => (Some(whole.payload(0)), "a payload"),
                _ => (None, ELEMENT),
            };
            self.store(arg, target, place);
        }
        let found = of.method(method, args.len());
        if matches!(method, "len" | "length") && found != Ty::Unknown {
            self.lengths.push(span);
        }
        found
    }

    /// The keys and values of a map literal and the elements of a set literal.
    pub(super) fn braces(&mut self, node: &Node, want: Option<Want>) -> Ty {
        let want = want.map_or(Ty::Unknown, |want| Ty::Is(want.ty.clone()));
        let types = match &want {
            Ty::Is(TypeAnn::Generic { name, args }) if name == "map" => &args[..],
            _ => &[],
        };
        let entries = match node {
            Node::MapLit { entries, .. } => &entries[..],
            _ => &[],
        };
        let filled = matches!(node, Node::SetLit { .. }) || !entries.is_empty();
        if let (Ty::Is(ty), true) = (&want, filled) {
            self.no_key(ty, node.span(), None);
        }
        for (key, value) in entries {
            for (at, part, place) in [(0, key, "a map key"), (1, value, "a map value")] {
                // An `i64` of a map takes what `insert` takes.
                let found = match declared_at(&want, "map", at) {
                    Some(ty) => self.store(part, Some(ty), ELEMENT),
                    None => self.store(part, types.get(at).cloned().map(Ty::Is), place),
                };
                if let (Ty::Is(of), 1) = (&want, at) {
                    self.float_entry(of, part, &found);
                }
                if let (Some(of), 0) = (types.first(), at) {
                    self.float_key(of, part, &found);
                }
                self.warn_part(Some(&want), ("map", at), (part, &Ty::Unknown));
            }
        }
        if let Node::SetLit { elements, .. } = node {
            for element in elements {
                let found = self.store(element, declared_at(&want, "set", 0), ELEMENT);
                if let Ty::Is(TypeAnn::Generic { name, args }) = &want {
                    if let ("set", Some(of)) = (name.as_str(), args.first()) {
                        self.float_key(of, element, &found);
                    }
                }
                self.warn_part(Some(&want), ("set", 0), (element, &found));
            }
        }
        Ty::Unknown
    }
}

/// `i64`, when `of`, a `kind<..>`, declares it for its argument `at`. Another declared type takes
/// what it took before: the store of a map keeps all 64 bits.
fn declared_at(of: &Ty, kind: &str, at: usize) -> Option<Ty> {
    let Ty::Is(TypeAnn::Generic { name, args }) = of else {
        return None;
    };
    let whole = name == kind && args.get(at) == Some(&TypeAnn::ScalarI64);
    whole.then_some(Ty::Is(TypeAnn::ScalarI64))
}
