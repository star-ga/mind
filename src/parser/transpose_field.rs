// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `x.T` in a program with a record that has a field `T`.
//!
//! The parser reads `x.T` as the transpose of a tensor, and the field of the record was not
//! read. With such a record the type of `x`, written or taken from the value of its `let`, says
//! which of the two is meant; where the file does not tell it, `x.T` stays the transpose.
//
// Rust today; the MIND replacement is the name pass of the self-hosted front end.

use std::collections::BTreeMap;

use super::P;
use crate::ast::{Literal, Module, Node, Pattern, Span, TypeAnn};
use crate::eval::closures::node_children_mut;

/// What the file and the project declare.
#[derive(Default)]
struct Declared {
    records: BTreeMap<String, Vec<(String, TypeAnn)>>,
    aliases: BTreeMap<String, TypeAnn>,
    results: BTreeMap<String, TypeAnn>,
    consts: BTreeMap<String, TypeAnn>,
}

/// Each name that one function binds, with the type of each binding where one is written.
type Locals = BTreeMap<String, Vec<Option<TypeAnn>>>;

impl P<'_> {
    /// Make each `x.T` of `module` that reads a record the read of its field.
    pub(super) fn fields_named_t(&self, module: &mut Module) {
        if !self.transposed {
            return;
        }
        let mut declared = Declared::default();
        declared.of_project();
        declared.collect(&module.items);
        let mut fields = declared.records.values().flatten();
        if !fields.any(|(field, _)| field == "T") {
            return;
        }
        for item in &mut module.items {
            declared.item(item, self.src);
        }
    }
}

/// The nodes below `node`, also in the bodies of functions.
pub(super) fn below(node: &mut Node) -> Vec<&mut Node> {
    match node {
        Node::FnDef(function, _) => function.body.iter_mut().collect(),
        Node::Closure(closure, _) => closure.body.iter_mut().collect(),
        Node::ImplBlock { methods, .. } => methods.iter_mut().collect(),
        _ => node_children_mut(node),
    }
}

/// Is the node that ends at `end` written with `.T`, and not as `tensor.transpose(x)`?
fn postfix(src: &str, end: usize) -> bool {
    let text = src.as_bytes()[..end].trim_ascii_end();
    text.strip_suffix(b"T")
        .is_some_and(|head| head.trim_ascii_end().ends_with(b"."))
}

impl Declared {
    /// The records of the other modules of the program.
    fn of_project(&mut self) {
        #[cfg(feature = "std-surface")]
        crate::ir::with_global_enums(|g| {
            for (name, (fields, types)) in g.structs.iter().chain(&g.qualified_structs) {
                let fields = fields.iter().cloned().zip(types.iter().cloned());
                self.records
                    .insert(last_part(name).to_string(), fields.collect());
            }
        });
    }

    /// The declarations of this file; one of them wins over one of the project.
    fn collect(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::StructDef { name, fields, .. } => {
                    let fields = fields.iter().map(|f| (f.name.clone(), f.ty.clone()));
                    self.records.insert(name.clone(), fields.collect());
                }
                Node::TypeAlias { name, target, .. } => {
                    self.aliases.insert(name.clone(), target.clone());
                }
                Node::FnDef(function, _) => {
                    if let Some(ty) = &function.ret_type {
                        self.results.insert(function.name.clone(), ty.clone());
                    }
                }
                Node::Const {
                    name, ty: Some(ty), ..
                } => {
                    self.consts.insert(name.clone(), ty.clone());
                }
                Node::Block { stmts, .. } => self.collect(stmts),
                _ => {}
            }
        }
    }

    /// One item of the file: a function has its own names.
    fn item(&self, node: &mut Node, src: &str) {
        match node {
            Node::Block { stmts, .. } => stmts.iter_mut().for_each(|n| self.item(n, src)),
            Node::ImplBlock { methods, .. } => methods.iter_mut().for_each(|n| self.item(n, src)),
            _ => {
                let mut locals = Locals::new();
                self.bindings(node, &mut locals);
                self.rewrite(node, &locals, src);
            }
        }
    }

    /// Each `.T` below `node` and then `node`.
    fn rewrite(&self, node: &mut Node, locals: &Locals, src: &str) {
        for part in below(node) {
            self.rewrite(part, locals, src);
        }
        let Node::CallTranspose {
            x,
            axes: None,
            span,
        } = node
        else {
            return;
        };
        let span: Span = *span;
        if !postfix(src, span.end()) {
            return;
        }
        // Where the type is not known, a tensor is transposed, and a build of a record stops there.
        let Some(TypeAnn::Named(name)) = self.type_of(x, locals) else {
            return;
        };
        if !self.has_t(&name) {
            return;
        }
        let receiver = std::mem::replace(x, Box::new(Node::Lit(Literal::Int(0), span)));
        *node = Node::FieldAccess {
            receiver,
            field: "T".to_string(),
            span,
        };
    }

    fn has_t(&self, record: &str) -> bool {
        let fields = self.records.get(last_part(record));
        fields.is_some_and(|fields| fields.iter().any(|(field, _)| field == "T"))
    }

    /// The type behind its aliases and its `&`.
    fn plain(&self, ty: &TypeAnn) -> TypeAnn {
        let mut ty = ty;
        // A cycle of aliases is refused later; here it only has to end.
        for _ in 0..16 {
            ty = match ty {
                TypeAnn::Ref { target, .. } => target,
                TypeAnn::Named(name) => match self.aliases.get(name) {
                    Some(target) => target,
                    None => break,
                },
                _ => break,
            };
        }
        ty.clone()
    }

    /// The type of `value` where the file writes it.
    fn type_of(&self, value: &Node, locals: &Locals) -> Option<TypeAnn> {
        let written = match value {
            Node::Lit(Literal::Ident(name), _) => match locals.get(name) {
                Some(all) => {
                    let mut types = all.iter().map(|ty| ty.as_ref().map(|ty| self.plain(ty)));
                    let first = types.next()??;
                    return types.all(|ty| ty.as_ref() == Some(&first)).then_some(first);
                }
                None => self.consts.get(name)?.clone(),
            },
            Node::Paren(inner, _) | Node::CallTranspose { x: inner, .. } => {
                return self.type_of(inner, locals);
            }
            Node::StructLit { name, .. } => TypeAnn::Named(name.clone()),
            Node::Call { callee, .. } => self.results.get(callee)?.clone(),
            Node::FieldAccess {
                receiver, field, ..
            } => {
                let Some(TypeAnn::Named(record)) = self.type_of(receiver, locals) else {
                    return None;
                };
                let fields = self.records.get(last_part(&record))?;
                fields.iter().find(|(name, _)| name == field)?.1.clone()
            }
            Node::IndexAccess { receiver, .. } => match self.type_of(receiver, locals)? {
                TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. } => *element,
                TypeAnn::Generic { name, mut args } if name == "array" => args.pop()?,
                _ => return None,
            },
            _ => return None,
        };
        Some(self.plain(&written))
    }

    /// The bindings of `node` and of each node below it, in the order of the text. A `let` without
    /// a written type has the type of its value, where the file writes that one.
    fn bindings(&self, node: &mut Node, out: &mut Locals) {
        let of_value = match node {
            Node::Let {
                ann: None, value, ..
            } => self.type_of(value, out),
            _ => None,
        };
        let mut bind = |name: &str, ty: Option<TypeAnn>| {
            out.entry(name.to_string()).or_default().push(ty);
        };
        match node {
            Node::FnDef(function, _) => {
                let params = function.params.iter();
                params.for_each(|p| bind(&p.name, Some(p.ty.clone())));
            }
            Node::Closure(closure, _) => {
                let params = closure.params.iter();
                params.for_each(|p| bind(&p.name, Some(p.ty.clone())));
            }
            Node::Let { name, ann, .. } => bind(name, ann.clone().or(of_value)),
            // A constant of a function hides one of the file with the same name.
            Node::Const { name, ty, .. } => bind(name, ty.clone()),
            Node::LetTuple { names, .. } => names.iter().for_each(|n| bind(n, None)),
            Node::For { var, .. } | Node::ForEach { var, .. } => bind(var, None),
            Node::Match { arms, .. } => {
                let mut patterns: Vec<&Pattern> = arms.iter().map(|arm| &arm.pattern).collect();
                while let Some(pattern) = patterns.pop() {
                    match pattern {
                        Pattern::Ident(name) => bind(name, None),
                        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
                            patterns.extend(parts);
                        }
                        Pattern::EnumStruct { fields, .. } => {
                            patterns.extend(fields.iter().map(|(_, part)| part));
                        }
                        Pattern::Literal(_) | Pattern::Wildcard => {}
                    }
                }
            }
            _ => {}
        }
        for part in below(node) {
            self.bindings(part, out);
        }
    }
}

/// `Point` of `crate.geometry.Point`, `B` of `E::B`.
fn last_part(name: &str) -> &str {
    let name = name.rsplit_once("::").map_or(name, |(_, last)| last);
    name.rsplit_once('.').map_or(name, |(_, last)| last)
}
