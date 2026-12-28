// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The length of a fixed buffer is part of its type. A `bytes[N]` where a `bytes[M]` with
//! another length is wanted is E2001, and `for` does not run over a buffer (E2005): it has
//! no element count at run time, so the loop would read it as a container record.
//!
//! The walk carries the wanted type down to the values that give it and returns the type that
//! a declaration proves for an expression. What no declaration proves is `None` and is never
//! refused: an address stays an `i64`, and it goes where an address went before.

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::callees::Callees;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::{
    Pretty, TYPE_ERR_CODE, diag_from_span, nerve_walk, scalar_class_of_ann, slice_abi,
};

#[path = "bytes_length_calls.rs"]
mod calls;
#[path = "bytes_numbers.rs"]
mod numbers;
#[path = "place_length.rs"]
mod places;
use numbers::is_buffer;

const FOR_OVER_BUFFER_CODE: &str = "E2005";

type Env = crate::scope_map::ScopeMap<TypeAnn>;
type Type = Option<TypeAnn>;

pub(super) fn check(module: &Module, src: &str, file: Option<&str>, errors: &mut Vec<Pretty>) {
    let aliases = LocalTypeAliases::new(&module.items);
    let mut walk = Walk {
        callees: Callees::of_module(module, &aliases),
        fields: slice_abi::struct_field_types(&module.items, None),
        aliases,
        payloads: BTreeMap::new(),
        local: BTreeSet::new(),
        returns: None,
        assigned: places::shared(module),
        names: places::Names::of(module),
        module,
        src,
        file,
        errors,
    };
    walk.declarations(&module.items);
    walk.sequence(&module.items, &mut Env::default(), None);
}

struct Walk<'a> {
    callees: Callees,
    fields: std::rc::Rc<slice_abi::StructFieldTypes>,
    aliases: LocalTypeAliases,
    /// (enum, variant) to the declared payload.
    payloads: BTreeMap<(String, String), Vec<TypeAnn>>,
    /// The functions that this module declares: one of them wins over a library name.
    local: BTreeSet<String>,
    /// The declared return type of the function that is walked.
    returns: Type,
    /// The names that a statement of this function assigns: the length of their value is not sure.
    assigned: BTreeSet<String>,
    /// What the program does with the names that take a value.
    names: places::Names,
    module: &'a Module,
    src: &'a str,
    file: Option<&'a str>,
    errors: &'a mut Vec<Pretty>,
}

/// N of `bytes[N]`.
fn extent(ty: &TypeAnn) -> Option<u64> {
    let TypeAnn::Named(name) = ty else {
        return None;
    };
    let digits = name.strip_prefix("bytes[")?.strip_suffix(']')?;
    digits.replace('_', "").parse().ok()
}

/// The element type of an array, a slice or a vector, and the value type of a map.
fn element(ty: &TypeAnn) -> Option<&TypeAnn> {
    match ty {
        TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => Some(element),
        TypeAnn::Ref { target, .. } => element(target),
        TypeAnn::Generic { name, args } => match name.as_str() {
            "Vec" | "array" => args.first(),
            "Map" | "map" => args.get(1),
            _ => None,
        },
        _ => None,
    }
}

/// The first pair of buffers at the same place of two types whose lengths differ.
fn clash<'t>(want: &'t TypeAnn, got: &'t TypeAnn) -> Option<(&'t TypeAnn, &'t TypeAnn)> {
    if let (Some(m), Some(n)) = (extent(want), extent(got)) {
        return (m != n).then_some((want, got));
    }
    match (want, got) {
        (TypeAnn::Tuple { elements: a }, TypeAnn::Tuple { elements: b }) => {
            a.iter().zip(b).find_map(|(a, b)| clash(a, b))
        }
        (TypeAnn::Generic { args: a, .. }, TypeAnn::Generic { args: b, .. }) => {
            a.iter().zip(b).find_map(|(a, b)| clash(a, b))
        }
        _ => clash(element(want)?, element(got)?),
    }
}

fn bind(env: &mut Env, name: &str, ty: Type) {
    match ty {
        Some(ty) => env.insert(name.to_string(), ty),
        None => env.remove(name),
    };
}

impl Walk<'_> {
    fn declarations(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::EnumDef { name, variants, .. } => {
                    for v in variants {
                        let payload: Vec<TypeAnn> =
                            v.payload.iter().map(|t| self.aliases.resolve(t)).collect();
                        // The fields of a struct variant, under the path that names it.
                        let path = format!("{name}::{}", v.name);
                        for (field, ty) in v.field_names.iter().zip(&payload) {
                            let key = (path.clone(), field.clone());
                            std::rc::Rc::make_mut(&mut self.fields).insert(key, ty.clone());
                        }
                        self.payloads
                            .insert((name.clone(), v.name.clone()), payload);
                    }
                }
                Node::FnDef(fd, _) => {
                    self.local.insert(fd.name.clone());
                }
                Node::Block { stmts, .. } => self.declarations(stmts),
                _ => {}
            }
        }
    }

    fn refuse(&mut self, span: Span, code: &'static str, message: String) {
        let error = diag_from_span(self.src, self.file, message, span, code);
        let known = |e: &Pretty| e.code == error.code && e.span == error.span;
        if !self.errors.iter().any(known) {
            self.errors.push(error);
        }
    }

    fn fit(&mut self, span: Span, want: Option<&TypeAnn>, got: &Type) {
        if is_buffer(got) && want.is_some_and(|want| scalar_class_of_ann(want).is_some()) {
            // 64 bits hold the address, and a function of std reads the buffer there.
            let word = want.is_some_and(numbers::is_word);
            let what = "expected a number, and this is";
            return self.no_buffer(span, TYPE_ERR_CODE, what, got, word);
        }
        let Some((m, n)) = want.zip(got.as_ref()).and_then(|(w, g)| clash(w, g)) else {
            return;
        };
        let (TypeAnn::Named(m), TypeAnn::Named(n)) = (m, n) else {
            return;
        };
        let message = format!("type mismatch: expected `{m}`, found `{n}`");
        self.refuse(span, TYPE_ERR_CODE, message);
    }

    /// Two branches of one value: without a wanted type they have one length.
    fn join(&mut self, span: Span, want: Option<&TypeAnn>, first: Type, next: Type) -> Type {
        if want.is_none() {
            self.fit(span, first.as_ref(), &next);
        }
        first.or(next)
    }

    fn visit(&mut self, node: &Node, env: &mut Env, want: Option<&TypeAnn>) -> Type {
        match node {
            Node::Paren(inner, _) => return self.visit(inner, env, want),
            Node::Block { stmts, .. } => return self.sequence(stmts, &mut env.clone(), want),
            Node::Region { body, .. } => return self.sequence(body, &mut env.clone(), want),
            Node::If { .. }
            | Node::While { .. }
            | Node::For { .. }
            | Node::ForEach { .. }
            | Node::Logical { .. } => return self.control(node, env, want),
            Node::Match {
                scrutinee, arms, ..
            } => return self.arms(scrutinee, arms, env, want),
            Node::ArrayLit { elements, .. } => return self.array(elements, env, want),
            Node::Tuple { elements, .. } => return self.tuple(elements, env, want),
            _ => {}
        }
        let got = self.value(node, env);
        self.note_use(node, want);
        self.fit(node.span(), want, &got);
        self.array_fit(node, want, &got);
        got
    }

    /// The `for` over a value: not over a buffer, else the element is bound.
    fn each(&mut self, var: &str, over: &Node, body: &[Node], env: &mut Env) {
        let on = self.visit(over, env, None);
        if let Some(n) = on.as_ref().and_then(extent) {
            let message = format!(
                "`for` does not run over a `bytes[{n}]` buffer: write an index loop, \
                 `for i in 0..{n} {{ let {var} = {buffer}[i]; }}`",
                buffer = match over {
                    Node::Lit(Literal::Ident(name), _) => name.as_str(),
                    _ => "b",
                }
            );
            self.refuse(over.span(), FOR_OVER_BUFFER_CODE, message);
        }
        let mut env = env.clone();
        bind(&mut env, var, on.as_ref().and_then(element).cloned());
        self.sequence(body, &mut env, None);
    }

    fn function(&mut self, params: &[crate::ast::Param], ret: &Type, body: &[Node], env: &Env) {
        let mut env = env.clone();
        for p in params {
            env.insert(p.name.clone(), self.aliases.resolve(&p.ty));
        }
        let want = ret.as_ref().map(|t| self.aliases.resolve(t));
        let outer = std::mem::replace(&mut self.returns, want.clone());
        let mut own = places::assigned(body);
        own.extend(self.assigned.iter().cloned());
        let seen = std::mem::replace(&mut self.assigned, own);
        self.apart(body, &mut env, want.as_ref());
        self.assigned = seen;
        self.returns = outer;
    }

    /// Statements and the expressions whose type a declaration gives.
    fn value(&mut self, node: &Node, env: &mut Env) -> Type {
        match node {
            Node::FnDef(fd, _) => self.function(&fd.params, &fd.ret_type, &fd.body, env),
            Node::Closure(c, _) => self.function(&c.params, &c.ret_type, &c.body, env),
            Node::Let {
                name, ann, value, ..
            }
            | Node::Const {
                name,
                ty: ann,
                value,
                ..
            } => {
                let want = ann.as_ref().map(|t| self.aliases.resolve(t));
                let got = self.visit(value, env, want.as_ref());
                bind(env, name, want.or(got));
            }
            Node::LetTuple { names, value, .. } => {
                let got = self.visit(value, env, None);
                for (i, name) in names.iter().enumerate() {
                    let part = match &got {
                        Some(TypeAnn::Tuple { elements }) => elements.get(i).cloned(),
                        _ => None,
                    };
                    bind(env, name, part);
                }
            }
            // The type of a binding is fixed where it is made.
            Node::Assign { name, value, .. } => self.reassign(name, value, env),
            Node::Return { value: Some(v), .. } => {
                let want = self.returns.clone();
                self.visit(v, env, want.as_ref());
            }
            Node::Lit(Literal::Ident(name), _) => {
                let constant = || crate::ir::module_const_type(name);
                return env
                    .get(name)
                    .cloned()
                    .or_else(|| constant().map(|t| self.aliases.resolve(&t)));
            }
            Node::As { .. }
            | Node::Binary { .. }
            | Node::Bitwise { .. }
            | Node::Neg { .. }
            | Node::Not { .. }
            | Node::BitNot { .. } => return self.computed(node, env),
            Node::Try { inner, .. } => {
                return match self.visit(inner, env, None) {
                    Some(TypeAnn::Generic { args, .. }) => args.first().cloned(),
                    _ => None,
                };
            }
            Node::Call { callee, args, span } => return self.call(callee, args, *span, env),
            Node::MethodCall {
                receiver,
                method,
                args,
                span,
            } => return self.method(receiver, method, args, *span, env),
            Node::StructLit { name, fields, .. } => {
                for f in fields {
                    let want = self.fields.get(&(name.clone(), f.name.clone())).cloned();
                    self.visit(&f.value, env, want.as_ref());
                }
                return Some(TypeAnn::Named(name.clone()));
            }
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let on = self.visit(receiver, env, None);
                return self.field(on, field);
            }
            Node::FieldAssign {
                receiver,
                field,
                value,
                ..
            } => {
                let on = self.visit(receiver, env, None);
                let want = self.field(on, field);
                self.visit(value, env, want.as_ref());
            }
            Node::IndexAccess {
                receiver, index, ..
            } => {
                let on = self.visit(receiver, env, None);
                // No address is an index.
                self.visit(index, env, Some(&TypeAnn::ScalarI32));
                return on.as_ref().and_then(element).cloned();
            }
            Node::IndexAssign {
                receiver,
                index,
                value,
                ..
            } => {
                let on = self.visit(receiver, env, None);
                self.visit(index, env, None);
                let want = on.as_ref().and_then(element).cloned();
                self.visit(value, env, want.as_ref());
            }
            Node::SliceRange {
                receiver,
                start,
                end,
                ..
            } => {
                let on = self.visit(receiver, env, None);
                self.visit(start, env, None);
                self.visit(end, env, None);
                let element = on.as_ref().and_then(element).cloned();
                return element.map(|e| TypeAnn::Slice {
                    mutable: false,
                    element: Box::new(e),
                });
            }
            _ => nerve_walk::for_each_child(node, &mut |child| {
                self.visit(child, env, None);
            }),
        }
        None
    }

    fn field(&self, on: Type, field: &str) -> Type {
        match on? {
            TypeAnn::Named(owner) => self.fields.get(&(owner, field.to_string())).cloned(),
            TypeAnn::Ref { target, .. } => self.field(Some(*target), field),
            TypeAnn::Tuple { elements } => elements.get(field.parse::<usize>().ok()?).cloned(),
            _ => None,
        }
    }
}
