// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The names that a module reads and does not bind where it reads them.
//!
//! A comment, a string, a field, a method and a local of a name are no use of an item of that
//! name. A binding holds to the end of its statement list, as the type check has it.

use std::collections::BTreeSet;

use crate::ast::{Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::type_checker::nerve_walk;

/// `(the module written before the name, the name)`.
pub(in crate::project) type FreeName<'a> = (Option<&'a str>, &'a str);

struct Walker<'a> {
    qualifiers: &'a [(Span, String)],
    /// The name, and whether a call of it calls the binding itself.
    locals: Vec<(&'a str, bool)>,
    generics: &'a [String],
    found: BTreeSet<FreeName<'a>>,
}

/// `lib.Mode::On` is the name `Mode` of `lib`.
fn head(written: &str) -> FreeName<'_> {
    let path = written.split_once("::").map_or(written, |(path, _)| path);
    path.rsplit_once('.')
        .map_or((None, path), |(module, name)| (Some(module), name))
}

impl<'a> Walker<'a> {
    fn value(&mut self, written: &'a str, span: Option<Span>, call: bool) {
        let mut spelled = self.qualifiers.iter();
        if let Some((_, module)) = spelled.find(|(at, _)| Some(*at) == span) {
            self.found.insert((Some(module.as_str()), written));
            return;
        }
        let local = self.locals.iter().rev().find(|(name, _)| *name == written);
        if !local.is_some_and(|(_, callable)| !call || *callable) {
            self.found.insert(head(written));
        }
    }

    fn type_name(&mut self, written: &'a str) {
        let (module, name) = head(written);
        if module.is_some() || !self.generics.iter().any(|own| own == name) {
            self.found.insert((module, name));
        }
    }

    fn ty(&mut self, ty: &'a TypeAnn) {
        match ty {
            TypeAnn::Named(name) => self.type_name(name),
            TypeAnn::Generic { name, args } => {
                self.type_name(name);
                args.iter().for_each(|arg| self.ty(arg));
            }
            TypeAnn::Slice { element, .. }
            | TypeAnn::Array { element, .. }
            | TypeAnn::SparseTensor { element, .. } => self.ty(element),
            TypeAnn::Ref { target, .. } => self.ty(target),
            TypeAnn::RawPtr { pointee, .. } => self.ty(pointee),
            TypeAnn::Tuple { elements } => elements.iter().for_each(|one| self.ty(one)),
            TypeAnn::FnPtr { params, ret } => {
                params.iter().for_each(|one| self.ty(one));
                ret.iter().for_each(|one| self.ty(one));
            }
            _ => {}
        }
    }

    fn bind(&mut self, name: &'a str, ty: Option<&TypeAnn>, closure: bool) {
        let callable = closure || matches!(ty, Some(TypeAnn::FnPtr { .. }));
        self.locals.push((name, callable));
    }

    fn pattern(&mut self, pattern: &'a Pattern) {
        match pattern {
            Pattern::EnumVariant { path, args } => {
                self.type_name(path);
                args.iter().for_each(|arg| self.pattern(arg));
            }
            Pattern::EnumStruct { path, fields } => {
                self.type_name(path);
                fields.iter().for_each(|(_, field)| self.pattern(field));
            }
            Pattern::Tuple(parts) => parts.iter().for_each(|part| self.pattern(part)),
            Pattern::Ident(name) => self.bind(name, None, false),
            Pattern::Literal(_) | Pattern::Wildcard => {}
        }
    }

    fn list(&mut self, stmts: &'a [Node]) {
        let mark = self.locals.len();
        stmts.iter().for_each(|stmt| self.node(stmt));
        self.locals.truncate(mark);
    }

    fn node(&mut self, node: &'a Node) {
        let mark = self.locals.len();
        match node {
            Node::Lit(Literal::Ident(name), span) => self.value(name, Some(*span), false),
            Node::Call { callee, args, span } => {
                self.value(callee, Some(*span), true);
                args.iter().for_each(|arg| self.node(arg));
            }
            Node::Let {
                name, ann, value, ..
            } => {
                ann.iter().for_each(|ty| self.ty(ty));
                self.node(value);
                let closure = matches!(value.as_ref(), Node::Closure(..));
                self.bind(name, ann.as_ref(), closure);
            }
            Node::LetTuple { names, value, .. } => {
                self.node(value);
                names.iter().for_each(|name| self.bind(name, None, false));
            }
            Node::Const {
                name, ty, value, ..
            } => {
                ty.iter().for_each(|ty| self.ty(ty));
                self.node(value);
                self.bind(name, ty.as_ref(), false);
            }
            Node::Assign { name, value, span } => {
                self.value(name, Some(*span), false);
                self.node(value);
            }
            Node::FnDef(fd, _) => {
                let outer = std::mem::replace(&mut self.generics, &fd.type_params);
                for param in &fd.params {
                    self.ty(&param.ty);
                    self.bind(&param.name, Some(&param.ty), false);
                }
                fd.ret_type.iter().for_each(|ty| self.ty(ty));
                self.list(&fd.body);
                self.locals.truncate(mark);
                self.generics = outer;
            }
            Node::Closure(closure, _) => {
                for name in &closure.captures {
                    self.value(name, None, false);
                }
                for param in &closure.params {
                    self.ty(&param.ty);
                    self.bind(&param.name, Some(&param.ty), false);
                }
                closure.ret_type.iter().for_each(|ty| self.ty(ty));
                self.list(&closure.body);
                self.locals.truncate(mark);
            }
            Node::If {
                cond,
                then_branch,
                else_branch,
                ..
            } => {
                self.node(cond);
                self.list(then_branch);
                else_branch.iter().for_each(|stmts| self.list(stmts));
            }
            Node::For {
                var,
                start,
                end,
                body,
                ..
            } => {
                self.node(start);
                self.node(end);
                self.bind(var, None, false);
                self.list(body);
                self.locals.truncate(mark);
            }
            Node::ForEach {
                var,
                collection,
                body,
                ..
            } => {
                self.node(collection);
                self.bind(var, None, false);
                self.list(body);
                self.locals.truncate(mark);
            }
            #[cfg(feature = "std-surface")]
            Node::While { cond, body, .. } => {
                self.node(cond);
                self.list(body);
            }
            #[cfg(feature = "std-surface")]
            Node::Region { body, .. } => self.list(body),
            Node::Block { stmts, .. } => self.list(stmts),
            Node::Match {
                scrutinee, arms, ..
            } => {
                self.node(scrutinee);
                for arm in arms {
                    self.pattern(&arm.pattern);
                    arm.guard.iter().for_each(|guard| self.node(guard));
                    self.node(&arm.body);
                    self.locals.truncate(mark);
                }
            }
            Node::StructLit { name, fields, .. } => {
                self.type_name(name);
                fields.iter().for_each(|field| self.node(&field.value));
            }
            Node::As { expr, ty, .. } => {
                self.ty(ty);
                self.node(expr);
            }
            Node::StructDef { fields, .. } => fields.iter().for_each(|field| self.ty(&field.ty)),
            Node::EnumDef { variants, .. } => {
                let payloads = variants.iter().flat_map(|variant| &variant.payload);
                payloads.for_each(|ty| self.ty(ty));
            }
            Node::TypeAlias { target: ty, .. } | Node::ExternConst { ty, .. } => self.ty(ty),
            Node::ExternBlock { fns, .. } => {
                for f in fns {
                    f.params.iter().for_each(|param| self.ty(&param.ty));
                    f.ret_type.iter().for_each(|ty| self.ty(ty));
                }
            }
            Node::TraitDef { methods, .. } => {
                for method in methods {
                    method.params.iter().for_each(|param| self.ty(&param.ty));
                    method.ret_type.iter().for_each(|ty| self.ty(ty));
                }
            }
            Node::ImplBlock {
                type_name, methods, ..
            } => {
                self.type_name(type_name);
                self.list(methods);
            }
            other => nerve_walk::for_each_child(other, &mut |child| self.node(child)),
        }
    }
}

/// Each name that `module` reads and does not bind there.
pub(in crate::project) fn free_names(module: &Module) -> BTreeSet<FreeName<'_>> {
    let mut walker = Walker {
        qualifiers: &module.spelling.call_qualifiers,
        locals: Vec::new(),
        generics: &[],
        found: BTreeSet::new(),
    };
    walker.list(&module.items);
    walker.found
}
