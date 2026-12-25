// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `(T,)` is another type than `T`: a value of one is no value of the other, and an operator
//! takes no tuple. The compiled form of `(e,)` is `e` (`eval::one_tuple`), so this is where the
//! two stay apart. A type that is not certain (`UNKNOWN`, a type parameter, a name that nothing
//! declares) refuses nothing.

use std::collections::BTreeMap;

use super::diag_from_span;
use super::slice_abi::{StructFieldTypes, call_signature, canonical, declared_field, std_callee};
use crate::ast::{BinOp, FnDefData, Literal, MatchArm, Node, Pattern, Span, TypeAnn};
use crate::diagnostics::Diagnostic;
use crate::doc::render_type;

const TYPE_MISMATCH: &str = "E2001";
const OPERAND_KIND: &str = "E2005";
const UNKNOWN: &str = "_";
#[rustfmt::skip]
const SCALARS: &[&str] = &[
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "isize", "usize", "f16", "bf16", "f32",
    "f64", "q16_16", "Q16_16", "bool", "String", "string", "str",
];

pub(super) fn check(
    items: &[Node],
    src: &str,
    file: Option<&str>,
    fields: &StructFieldTypes,
    errs: &mut Vec<Diagnostic>,
) {
    let mut judge = Judge {
        src,
        file,
        fields,
        fns: BTreeMap::new(),
        payloads: BTreeMap::new(),
        names: Vec::new(),
        results: Vec::new(),
        errs,
    };
    judge.declare(items);
    judge.items(items);
}

/// Whether the judge has work: a `,` before a `)`, or a signature from another file.
pub(super) fn applies(items: &[Node], src: &str) -> bool {
    let ends = |rest: &str| matches!(skip(rest, " \t\r\n"), rest if rest.starts_with(')'));
    items.iter().any(|item| matches!(item, Node::Import { .. }))
        || src.match_indices(',').any(|(at, _)| ends(&src[at + 1..]))
}

/// `text` behind its leading comments and characters of `set`.
fn skip<'t>(text: &'t str, set: &str) -> &'t str {
    let mut rest = text;
    loop {
        let next = rest.trim_start_matches(|c| set.contains(c));
        let next = if next.starts_with("//") {
            next.find('\n').map_or("", |end| &next[end..])
        } else if next.starts_with("/*") {
            next.find("*/").map_or("", |end| &next[end + 2..])
        } else {
            return next;
        };
        rest = next;
    }
}

fn unknown() -> TypeAnn {
    TypeAnn::Named(UNKNOWN.to_string())
}

fn is_one(ty: &TypeAnn) -> bool {
    matches!(ty, TypeAnn::Tuple { elements } if elements.len() == 1)
}

struct Judge<'a> {
    src: &'a str,
    file: Option<&'a str>,
    fields: &'a StructFieldTypes,
    fns: BTreeMap<&'a str, &'a FnDefData>,
    /// Payload types by `Enum::Variant`.
    payloads: BTreeMap<String, &'a [TypeAnn]>,
    names: Vec<(String, TypeAnn)>,
    /// The declared result of each open function or closure.
    results: Vec<TypeAnn>,
    errs: &'a mut Vec<Diagnostic>,
}

impl<'a> Judge<'a> {
    fn declare(&mut self, items: &'a [Node]) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => drop(self.fns.insert(&fd.name, fd)),
                Node::ImplBlock { methods, .. } => self.declare(methods),
                Node::Block { stmts, .. } => self.declare(stmts),
                Node::EnumDef { name, variants, .. } => {
                    for v in variants {
                        self.payloads
                            .insert(format!("{name}::{}", v.name), &v.payload);
                    }
                }
                _ => {}
            }
        }
    }

    /// The names of a module first, then what its functions do with them.
    fn items(&mut self, items: &'a [Node]) {
        let nests = |item: &Node| {
            matches!(
                item,
                Node::FnDef(..) | Node::ImplBlock { .. } | Node::Block { .. }
            )
        };
        let mark = self.names.len();
        for item in items.iter().filter(|item| !nests(item)) {
            self.visit(item, None);
        }
        for item in items {
            match item {
                Node::FnDef(..) => drop(self.visit(item, None)),
                Node::ImplBlock { methods, .. } => self.items(methods),
                Node::Block { stmts, .. } => self.items(stmts),
                _ => {}
            }
        }
        self.names.truncate(mark);
    }

    fn report(&mut self, at: Span, code: &'static str, text: String) {
        let found = diag_from_span(self.src, self.file, text, at, code);
        // The comparison by parts reports the same operator: one report, the type mismatch.
        let place = |d: &Diagnostic| d.span.as_ref().map(|at| (at.line, at.column));
        if code == TYPE_MISMATCH {
            let same = place(&found);
            self.errs.retain(|d| d.code != "E2004" || place(d) != same);
        }
        self.errs.push(found);
    }

    fn bind(&mut self, name: &str, ty: TypeAnn) {
        self.names.push((name.to_string(), ty));
    }

    fn bound(&self, name: &str) -> Option<&TypeAnn> {
        let found = self.names.iter().rev().find(|(bound, _)| bound == name);
        found.map(|(_, ty)| ty)
    }

    /// Whether `ty` is certain and no tuple of one element.
    fn is_other(&self, ty: &TypeAnn) -> bool {
        match ty {
            TypeAnn::Named(name) => {
                SCALARS.contains(&name.as_str())
                    || self.fields.keys().any(|(owner, _)| owner == name)
            }
            TypeAnn::Ref { .. } | TypeAnn::RawPtr { .. } => false,
            ty => !is_one(ty),
        }
    }

    /// Whether one of the two types has a tuple of one element where the other has none.
    fn clash(&self, want: &TypeAnn, have: &TypeAnn) -> bool {
        use TypeAnn as T;
        match (want, have) {
            (T::Tuple { elements: a }, T::Tuple { elements: b }) if a.len() == b.len() => {
                a.iter().zip(b).any(|(a, b)| self.clash(a, b))
            }
            (T::Array { element: a, .. }, T::Array { element: b, .. }) => self.clash(a, b),
            (T::Generic { name: a, args: x }, T::Generic { name: b, args: y }) if a == b => {
                x.iter().zip(y).any(|(a, b)| self.clash(a, b))
            }
            (a, b) => (is_one(a) && self.is_other(b)) || (is_one(b) && self.is_other(a)),
        }
    }

    fn fit(&mut self, want: &TypeAnn, have: &TypeAnn, at: Span) {
        if self.clash(want, have) {
            let (want_text, have_text) = (render_type(want), render_type(have));
            let help = if is_one(have) && !is_one(want) {
                "; `.0` reads the element of a tuple of one"
            } else if is_one(want) && !is_one(have) {
                "; a tuple of one element is written `(e,)`"
            } else {
                ""
            };
            let text = format!("type mismatch: expected `{want_text}`, found `{have_text}`{help}");
            self.report(at, TYPE_MISMATCH, text);
        }
    }

    /// A value that must be no tuple of one element, for a reason of its own.
    fn plain(&mut self, node: &'a Node, role: &str) {
        let ty = self.visit(node, None);
        if is_one(&ty) {
            let text = format!("type mismatch: {role} is the tuple `{}`", render_type(&ty));
            self.report(node.span(), TYPE_MISMATCH, text);
        }
    }

    /// Where the operator between `left` and `right` stands.
    fn operator(&self, left: &Node, right: &Node, whole: Span) -> Span {
        let Some(between) = self.src.get(left.span_end()..right.span().start()) else {
            return whole;
        };
        let rest = skip(between, " \t\r\n)");
        let at = right.span().start() - rest.len();
        Span::new(at, at + 1)
    }

    fn operands(&mut self, left: &'a Node, right: &'a Node, whole: Span) -> TypeAnn {
        let (l, r) = (self.visit(left, None), self.visit(right, None));
        if let Some(one) = [&l, &r].into_iter().find(|ty| is_one(ty)) {
            let at = self.operator(left, right, whole);
            self.no_operand(at, one);
            return unknown();
        }
        l
    }

    fn no_operand(&mut self, at: Span, ty: &TypeAnn) {
        let text = format!(
            "this operator does not take the tuple `{}`; `.0` reads its element",
            render_type(ty)
        );
        self.report(at, OPERAND_KIND, text);
    }

    /// Statements in a scope of their own; the last one is their value.
    fn block(&mut self, stmts: &'a [Node], want: Option<&TypeAnn>) -> TypeAnn {
        let mark = self.names.len();
        let mut ty = unknown();
        for (i, stmt) in stmts.iter().enumerate() {
            ty = self.visit(stmt, want.filter(|_| i + 1 == stmts.len()));
        }
        self.names.truncate(mark);
        ty
    }

    fn body(&mut self, params: &[crate::ast::Param], ret: Option<&TypeAnn>, body: &'a [Node]) {
        let mark = self.names.len();
        for p in params {
            self.bind(&p.name, canonical(&p.ty));
        }
        let ret = ret.map(canonical);
        self.results.push(ret.clone().unwrap_or_else(unknown));
        self.block(body, ret.as_ref());
        self.results.pop();
        self.names.truncate(mark);
    }

    fn args(&mut self, args: &'a [Node], want: &[TypeAnn]) -> Vec<TypeAnn> {
        let args = args.iter().enumerate();
        args.map(|(i, arg)| self.visit(arg, want.get(i))).collect()
    }

    /// The parameter and result types of a function.
    fn signature(&self, callee: &str, at: Span) -> Option<(Vec<TypeAnn>, Option<TypeAnn>)> {
        match self.fns.get(callee) {
            Some(fd) => {
                let params = fd.params.iter().map(|p| canonical(&p.ty)).collect();
                Some((params, fd.ret_type.as_ref().map(canonical)))
            }
            // A `std` function keeps any value in its `i64` slots.
            None if std_callee(callee, at) => None,
            None => call_signature(callee, at),
        }
    }

    fn call(
        &mut self,
        callee: &str,
        args: &'a [Node],
        at: Span,
        want: Option<&TypeAnn>,
    ) -> TypeAnn {
        if let Some(ty) = self.bound(callee) {
            let (params, ret) = match ty {
                TypeAnn::FnPtr { params, ret } => (params.clone(), ret.clone()),
                _ => (Vec::new(), None),
            };
            self.args(args, &params);
            return ret.map_or_else(unknown, |ret| *ret);
        }
        if let Some(payload) = self.payloads.get(callee) {
            let payload: Vec<TypeAnn> = payload.iter().map(canonical).collect();
            self.args(args, &payload);
            return unknown();
        }
        let variant = callee.rsplit("::").next().unwrap_or(callee);
        if let ("Some" | "Ok" | "Err", [arg]) = (variant, args) {
            let slot = usize::from(variant == "Err");
            let sum = match want {
                Some(TypeAnn::Generic { args, .. }) => args.get(slot),
                _ => None,
            };
            let ty = self.visit(arg, sum);
            let (name, args) = match variant {
                "Some" => ("Option", vec![ty]),
                "Ok" => ("Result", vec![ty, unknown()]),
                _ => ("Result", vec![unknown(), ty]),
            };
            let name = name.to_string();
            return TypeAnn::Generic { name, args };
        }
        let (params, ret) = self.signature(callee, at).unwrap_or_default();
        self.args(args, &params);
        ret.unwrap_or_else(unknown)
    }

    fn method(&mut self, receiver: &'a Node, method: &str, args: &'a [Node], at: Span) -> TypeAnn {
        let ty = self.visit(receiver, None);
        let ty = match ty {
            TypeAnn::Ref { target, .. } => *target,
            ty => ty,
        };
        let (params, ret) = match &ty {
            TypeAnn::Named(name) => {
                let name = name.rsplit('.').next().unwrap_or(name).to_lowercase();
                match self.signature(&format!("{name}_{method}"), at) {
                    Some((params, ret)) if params.len() == args.len() + 1 => {
                        (params[1..].to_vec(), ret)
                    }
                    _ => (Vec::new(), None),
                }
            }
            TypeAnn::Generic { name, args } if matches!(name.as_str(), "Option" | "Result") => {
                let value = args.first().cloned();
                match method {
                    "unwrap" | "expect" => (Vec::new(), value),
                    "unwrap_or" => (value.clone().into_iter().collect(), value),
                    _ => (Vec::new(), None),
                }
            }
            _ => (Vec::new(), None),
        };
        self.args(args, &params);
        ret.unwrap_or_else(unknown)
    }

    fn pattern(&mut self, pattern: &Pattern, ty: &TypeAnn, at: Span) {
        let slots = |count: usize, of: &[TypeAnn]| -> Vec<TypeAnn> {
            let of = (0..count).map(|i| of.get(i).cloned());
            of.map(|ty| ty.unwrap_or_else(unknown)).collect()
        };
        let (parts, types): (Vec<&Pattern>, Vec<TypeAnn>) = match pattern {
            Pattern::Ident(name) => return self.bind(name, ty.clone()),
            Pattern::Literal(_) | Pattern::Wildcard => return,
            Pattern::Tuple(parts) => {
                let holes = vec![unknown(); parts.len()];
                self.fit(ty, &TypeAnn::Tuple { elements: holes }, at);
                let types = match ty {
                    TypeAnn::Tuple { elements } => elements.as_slice(),
                    _ => &[],
                };
                (parts.iter().collect(), slots(parts.len(), types))
            }
            Pattern::EnumVariant { path, args } => {
                let types = match (path.rsplit("::").next(), ty) {
                    (Some("Some" | "Ok"), TypeAnn::Generic { args, .. }) => slots(1, args),
                    (Some("Err"), TypeAnn::Generic { args, .. }) => slots(2, args).split_off(1),
                    _ => match self.payloads.get(path) {
                        Some(payload) => payload.iter().map(canonical).collect(),
                        None => Vec::new(),
                    },
                };
                (args.iter().collect(), slots(args.len(), &types))
            }
            Pattern::EnumStruct { fields, .. } => {
                let parts = fields.iter().map(|(_, part)| part).collect();
                (parts, slots(fields.len(), &[]))
            }
        };
        for (part, ty) in parts.into_iter().zip(&types) {
            self.pattern(part, ty, at);
        }
    }

    fn arms(&mut self, value: &'a Node, arms: &'a [MatchArm], want: Option<&TypeAnn>) -> TypeAnn {
        let value = self.visit(value, None);
        let mut ty = unknown();
        for arm in arms {
            let mark = self.names.len();
            self.pattern(&arm.pattern, &value, arm.span);
            if let Some(guard) = &arm.guard {
                self.visit(guard, None);
            }
            let body = self.visit(&arm.body, want);
            self.names.truncate(mark);
            ty = if ty == unknown() { body } else { ty };
        }
        ty
    }
}

#[path = "one_tuple_visit.rs"]
mod visit;
