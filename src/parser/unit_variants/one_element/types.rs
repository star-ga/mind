// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The types that a file writes at the places of its values.

use std::collections::{BTreeMap, BTreeSet};

use super::names::PAYLOADS;
use crate::ast::{Module, Node, Param, TypeAnn};

/// The type of a place.
#[derive(Clone, PartialEq)]
pub(super) enum Want {
    /// No type is written: a value.
    Value,
    Type(TypeAnn),
    /// The type stands in another file.
    Unknown,
}

/// What `{ a }` is at a place.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Block,
    Set,
    Unknown,
}

/// The types that the language names itself.
const OWN: [&str; 24] = [
    "string", "String", "bytes", "bool", "char", "unit", "i8", "i16", "i32", "i64", "u8", "u16",
    "u32", "u64", "isize", "usize", "f16", "bf16", "f32", "f64", "q16_16", "Q16_16", "Tensor",
    "tensor",
];

/// The parameters and the result.
type Head = (Vec<Want>, Want);

#[derive(Default)]
pub(super) struct Types {
    fns: BTreeMap<String, Vec<Head>>,
    /// The methods by name, each with the type that has it.
    methods: BTreeMap<String, Vec<(String, Head)>>,
    /// The fields by name, each with its record.
    fields: BTreeMap<String, Vec<(String, Want)>>,
    /// The parts of the variants by the name of the variant, each with its enum.
    variants: BTreeMap<String, Vec<(String, Vec<Want>)>>,
    aliases: BTreeMap<String, TypeAnn>,
    /// The records, the enums and the type parameters.
    names: BTreeSet<String>,
    /// The starts of the calls with a module in front of them.
    qualified: BTreeSet<usize>,
    /// Does the file import a module that is not of std?
    imports: bool,
}

/// The one answer of `wants`, or `Unknown`.
fn agreed(mut wants: impl Iterator<Item = Want>) -> Want {
    let first = wants.next().unwrap_or(Want::Unknown);
    if wants.all(|want| want == first) {
        first
    } else {
        Want::Unknown
    }
}

/// What stands before the last name of `path`: `E` of `E::V`.
fn front(path: &str) -> Option<TypeAnn> {
    let (front, _) = path.rsplit_once([':', '.'])?;
    Some(TypeAnn::Named(front.trim_end_matches(':').to_string()))
}

impl Types {
    pub(super) fn of(module: &Module) -> Self {
        let calls = module.spelling.call_qualifiers.iter();
        let mut types = Types {
            qualified: calls.map(|(span, _)| span.start()).collect(),
            ..Types::default()
        };
        types.read(&module.items);
        types
    }

    fn read(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::FnDef(f, _) => {
                    let (params, result) = self.head(&f.type_params, &f.params, &f.ret_type);
                    let params = params.into_iter().map(|(_, want)| want).collect();
                    let heads = self.fns.entry(f.name.clone()).or_default();
                    heads.push((params, result));
                    self.names.extend(f.type_params.iter().cloned());
                    self.read(&f.body);
                }
                Node::ImplBlock {
                    type_name, methods, ..
                } => {
                    for method in methods {
                        if let Node::FnDef(f, _) = method {
                            let (params, result) =
                                self.head(&f.type_params, &f.params, &f.ret_type);
                            let params = params.into_iter().skip(1).map(|(_, want)| want);
                            let head = (type_name.clone(), (params.collect(), result));
                            self.methods.entry(f.name.clone()).or_default().push(head);
                        }
                    }
                }
                Node::Block { stmts, .. } => self.read(stmts),
                Node::Import { path, .. } => {
                    self.imports |= path.first().is_some_and(|root| root != "std");
                }
                Node::TypeAlias { name, target, .. } => {
                    self.aliases.insert(name.clone(), target.clone());
                }
                Node::StructDef { name, fields, .. } => {
                    self.names.insert(name.clone());
                    for field in fields {
                        let own = (name.clone(), self.written(&field.ty));
                        self.fields.entry(field.name.clone()).or_default().push(own);
                    }
                }
                Node::EnumDef { name, variants, .. } => {
                    self.names.insert(name.clone());
                    for variant in variants {
                        let parts: Vec<Want> =
                            variant.payload.iter().map(|ty| self.written(ty)).collect();
                        for (field, want) in variant.field_names.iter().zip(&parts) {
                            let own = (variant.name.clone(), want.clone());
                            self.fields.entry(field.clone()).or_default().push(own);
                        }
                        let all = self.variants.entry(variant.name.clone()).or_default();
                        all.push((name.clone(), parts));
                    }
                }
                _ => {}
            }
        }
    }

    pub(super) fn written(&self, ann: &TypeAnn) -> Want {
        Want::Type(ann.clone())
    }

    /// The parameters with their types and the result. A type parameter is a value.
    pub(super) fn head(
        &self,
        generic: &[String],
        params: &[Param],
        result: &Option<TypeAnn>,
    ) -> (Vec<(String, Want)>, Want) {
        let want = |ty: &TypeAnn| match ty {
            TypeAnn::Named(name) if generic.contains(name) => Want::Value,
            ty => self.written(ty),
        };
        let params = params.iter().map(|p| (p.name.clone(), want(&p.ty)));
        (params.collect(), result.as_ref().map_or(Want::Value, want))
    }

    /// The type behind the aliases and the references of the file.
    pub(super) fn resolve<'t>(&'t self, mut ty: &'t TypeAnn) -> &'t TypeAnn {
        for _ in 0..=self.aliases.len() {
            ty = match ty {
                TypeAnn::Ref { target, .. } => target,
                TypeAnn::Named(name) => match self.aliases.get(name) {
                    Some(target) => target,
                    None => break,
                },
                _ => break,
            };
        }
        ty
    }

    pub(super) fn kind(&self, want: &Want) -> Kind {
        let ty = match want {
            Want::Value => return Kind::Block,
            Want::Unknown => return Kind::Unknown,
            Want::Type(ty) => self.resolve(ty),
        };
        match ty {
            TypeAnn::Named(name) | TypeAnn::Generic { name, .. } if self.names.contains(name) => {
                Kind::Block
            }
            TypeAnn::Named(name) | TypeAnn::Generic { name, .. } if name == "set" => Kind::Set,
            TypeAnn::Named(name) if !OWN.contains(&name.as_str()) => Kind::Unknown,
            _ => Kind::Block,
        }
    }

    /// The type of an element of the collection `of`.
    pub(super) fn element(&self, of: &Want) -> Want {
        let Want::Type(ty) = of else {
            return Want::Unknown;
        };
        match self.resolve(ty) {
            TypeAnn::Generic { args, .. } => match args.last() {
                Some(ty) => Want::Type(ty.clone()),
                None => Want::Unknown,
            },
            TypeAnn::Slice { element, .. } | TypeAnn::Array { element, .. } => {
                Want::Type((**element).clone())
            }
            _ => Want::Unknown,
        }
    }

    /// What `get`, `contains` and `remove` of `of` take: a key of a map, an element of a set.
    pub(super) fn key(&self, of: &Want) -> Want {
        let Want::Type(ty) = of else {
            return Want::Unknown;
        };
        match self.resolve(ty) {
            TypeAnn::Generic { name, args } if name == "map" || name == "set" => {
                args.first().cloned().map_or(Want::Unknown, Want::Type)
            }
            _ => Want::Value,
        }
    }

    /// The place inside of a literal that stands at a place of type `want`.
    pub(super) fn inside(&self, want: &Want) -> Want {
        match want {
            Want::Value => Want::Value,
            want => self.element(want),
        }
    }

    /// Part `at` of a tuple that stands at a place of type `want`.
    pub(super) fn part(&self, want: &Want, at: usize) -> Want {
        match want {
            Want::Type(ty) => match self.resolve(ty) {
                TypeAnn::Tuple { elements } => {
                    elements.get(at).cloned().map_or(Want::Value, Want::Type)
                }
                _ if self.kind(want) == Kind::Unknown => Want::Unknown,
                _ => Want::Value,
            },
            // A name takes the part, and no type is written for it.
            Want::Value | Want::Unknown => Want::Unknown,
        }
    }

    pub(super) fn field(&self, owner: Option<&str>, field: &str) -> Want {
        let all = self.fields.get(field).map_or(&[][..], Vec::as_slice);
        let Some(path) = owner.filter(|path| *path != "Self") else {
            return agreed(all.iter().map(|(_, want)| want.clone()));
        };
        let last = path.rsplit([':', '.']).next().unwrap_or(path);
        let last = TypeAnn::Named(last.to_string());
        let (TypeAnn::Named(record) | TypeAnn::Generic { name: record, .. }) = self.resolve(&last)
        else {
            return Want::Unknown;
        };
        let of = all
            .iter()
            .filter(|(of, _)| of == record && self.is_own(path));
        agreed(of.map(|(_, want)| want.clone()))
    }

    /// The record or the enum of this file that `ty` is.
    fn own<'t>(&'t self, ty: &'t TypeAnn) -> Option<&'t String> {
        match self.resolve(ty) {
            TypeAnn::Named(name) | TypeAnn::Generic { name, .. } if self.names.contains(name) => {
                Some(name)
            }
            _ => None,
        }
    }

    /// Is `want` a record or an enum of this file?
    pub(super) fn is_declared(&self, want: &Want) -> bool {
        matches!(want, Want::Type(ty) if self.own(ty).is_some())
    }

    /// Does this file declare what stands before the last name of `path`? A record or an enum of
    /// another file can have a field or a variant of the same name.
    fn is_own(&self, path: &str) -> bool {
        front(path).is_none_or(|front| {
            matches!(&front, TypeAnn::Named(name) if name == "Self") || self.own(&front).is_some()
        })
    }

    /// Parameter `at` of the method `name` of a value of type `of`, when the file declares one.
    pub(super) fn method(&self, of: &Want, name: &str, at: usize) -> Option<Want> {
        let heads = self.methods.get(name)?;
        let own = match of {
            Want::Type(ty) => self.own(ty),
            _ => None,
        };
        let of_it = |ty: &String| self.own(&TypeAnn::Named(ty.clone())) == own;
        let heads = heads.iter().filter(|(ty, _)| own.is_none() || of_it(ty));
        let params = heads.map(|(_, (params, _))| params.get(at).cloned());
        Some(agreed(params.map(|want| want.unwrap_or(Want::Unknown))))
    }

    /// The functions that `call` can name, when it names one of this file.
    fn heads(&self, call: &Node) -> Option<&Vec<Head>> {
        match call {
            Node::Call { callee, span, .. } if !self.qualified.contains(&span.start()) => {
                self.fns.get(callee)
            }
            _ => None,
        }
    }

    pub(super) fn result(&self, call: &Node) -> Want {
        let heads = self.heads(call).map_or(&[][..], Vec::as_slice);
        agreed(heads.iter().map(|(_, result)| result.clone()))
    }

    /// The type of argument `at` of `call`, which stands at a place of type `want`.
    pub(super) fn argument(&self, call: &Node, at: usize, want: &Want) -> Want {
        let Node::Call { callee, span, .. } = call else {
            return Want::Unknown;
        };
        if let Some(heads) = self.heads(call) {
            let params = heads.iter().map(|(params, _)| params.get(at).cloned());
            return agreed(params.map(|want| want.unwrap_or(Want::Unknown)));
        }
        let name = callee.rsplit([':', '.']).next().unwrap_or(callee);
        if let Some(variants) = self.variants.get(name).filter(|_| self.is_own(callee)) {
            let front = front(callee);
            let own = front.as_ref().and_then(|front| self.own(front));
            let of_it = variants
                .iter()
                .filter(|(of, _)| own.is_none_or(|own| own == of));
            let parts = of_it.map(|(_, parts)| parts.get(at).cloned());
            return agreed(parts.map(|want| want.unwrap_or(Want::Unknown)));
        }
        match name {
            // `other.println(s)`, also as `println(s)`, can be a function of the module.
            "print" | "println" | "eprint" | "eprintln"
                if self.imports || self.qualified.contains(&span.start()) =>
            {
                Want::Unknown
            }
            "print" | "println" | "eprint" | "eprintln" => Want::Value,
            name if PAYLOADS.contains(&name) => self.payload(want, name),
            _ => Want::Unknown,
        }
    }

    /// The payload of the prelude variant `name` at a place of type `want`.
    fn payload(&self, want: &Want, name: &str) -> Want {
        let Want::Type(ty) = want else {
            return Want::Unknown;
        };
        match self.resolve(ty) {
            TypeAnn::Generic { args, .. } => {
                let at = usize::from(name == "Err");
                args.get(at).cloned().map_or(Want::Unknown, Want::Type)
            }
            _ => Want::Unknown,
        }
    }

    /// The part `step` of a value of type `want`: an element of a tuple, or a payload.
    pub(super) fn step(&self, want: &Want, step: &str) -> Want {
        match step.parse() {
            Ok(at) => self.part(want, at),
            Err(_) => self.payload(want, step),
        }
    }
}
