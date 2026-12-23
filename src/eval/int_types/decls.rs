// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations that the integer pass reads, one source per engine.

use std::any::Any;
use std::collections::BTreeMap;

use super::generics;
use super::ty::{Ty, generic};
use crate::ast::{Literal, Module, Node, Span, TypeAnn};
use crate::eval::declared_width::{apply_narrow_kind, narrow_scalar_kind};
use crate::eval::type_aliases::resolve_active;

/// The declared type of a constant. A literal that its narrow type cannot hold stays the plain
/// number that both back ends read: the program is wrong, and a wrap would give it a new value.
pub(super) fn constant_type(ty: &Option<TypeAnn>, value: &Node) -> Option<TypeAnn> {
    let Some(ty) = ty else {
        return matches!(value, Node::Lit(Literal::Int(_), _)).then_some(TypeAnn::ScalarI64);
    };
    let declared = resolve_active(ty);
    let holds = match (narrow_scalar_kind(&declared), value) {
        (Some(kind), Node::Lit(Literal::Int(n), _)) => apply_narrow_kind(*n, kind) == *n,
        _ => true,
    };
    holds.then_some(declared)
}

/// The signature of a callee, as declared.
#[derive(Clone, Default)]
pub(in crate::eval) struct Declared {
    pub(crate) type_params: Vec<String>,
    pub(crate) params: Vec<TypeAnn>,
    pub(crate) ret: Option<TypeAnn>,
}

impl Declared {
    /// The result of a call with arguments of `types`.
    pub(super) fn at(&self, types: &[Ty]) -> Ty {
        match &self.ret {
            Some(ret) if !self.type_params.is_empty() => {
                let given = generics::given(&self.type_params, &self.params, types);
                let ret = generics::replace(&resolve_active(ret), &self.type_params, &given);
                Ty::of(&ret)
            }
            Some(ret) => Ty::Is(resolve_active(ret)),
            None => Ty::No,
        }
    }
}

/// The names of one engine. A lookup that finds no single declaration gives `None`.
pub(in crate::eval) trait Decls {
    fn callee(&self, name: &str, span: Span) -> Option<Declared>;
    /// The free function that a method call names (`h_find` for `h.find(..)`).
    fn method(&self, function: &str) -> Option<Declared>;
    fn constant(&self, name: &str, span: Span) -> Option<TypeAnn>;
    /// Is the name at `span` written with its module (`lib.K`)? The lowering has the complete name
    /// of such a constant in the AST already (`qualified_consts`).
    fn qualified(&self, _span: Span) -> bool {
        false
    }
    /// The number that a constant of the module is written with.
    fn number(&self, _name: &str) -> Option<i64> {
        None
    }
    /// The call at `span` has another number of arguments than its callee declares.
    fn wrong_call(&self, _span: Span) {}
    /// The function that a generic callee is at arguments of `types`, in an engine that does not
    /// make one itself.
    fn instance(&self, _callee: &str, _span: Span, _types: &[Ty]) -> Option<String> {
        None
    }
    /// The module of the code that is typed now.
    fn owner(&self) -> Option<String>;
    fn schemas(&self) -> &Schemas;

    /// Enter the scope of the function `name`, until the value drops.
    fn enter(&self, _name: &str) -> Option<Box<dyn Any>> {
        None
    }

    fn resolve(&self, ty: &TypeAnn) -> TypeAnn {
        resolve_active(ty)
    }

    fn field(&self, owner: &str, field: &str) -> Option<TypeAnn> {
        let (names, types) = self.schemas().fields(owner, self.owner().as_deref())?;
        let at = names.iter().position(|name| name == field)?;
        types.get(at).cloned()
    }

    /// Is `name` a struct of the program? A string has its own methods in each engine.
    fn has_fields(&self, name: &str) -> bool {
        if matches!(name, "String" | "string") {
            return false;
        }
        let schema = self.schemas().fields(name, self.owner().as_deref());
        schema.is_some()
    }

    fn payload(&self, path: &str) -> Option<(Vec<TypeAnn>, Vec<String>)> {
        self.schemas().payload(path)
    }

    /// The type of `path(args)` when `path` is the constructor of a variant.
    fn variant(&self, path: &str, types: &[Ty]) -> Ty {
        let first = || types.first().cloned().unwrap_or(Ty::No).ann();
        match path.rsplit("::").next() {
            Some("Some") => generic("Option", vec![first()]),
            Some("Ok") => generic("Result", vec![first(), Ty::No.ann()]),
            Some("Err") => generic("Result", vec![Ty::No.ann(), first()]),
            _ => match path.rsplit_once("::") {
                Some((name, _)) if self.payload(path).is_some() => {
                    Ty::Is(TypeAnn::Named(name.to_string()))
                }
                _ => Ty::No,
            },
        }
    }
}

type Fields = (Vec<String>, Vec<TypeAnn>);

/// The struct and enum declarations of a module, then those of its project.
pub(in crate::eval) struct Schemas {
    /// `None` when two declarations of the name disagree.
    structs: BTreeMap<String, Option<Fields>>,
    payloads: BTreeMap<String, Fields>,
}

impl Schemas {
    pub(crate) fn new(module: &Module) -> Self {
        let mut found = Schemas {
            structs: BTreeMap::new(),
            payloads: BTreeMap::new(),
        };
        found.add(&module.items);
        found
    }

    fn add(&mut self, items: &[Node]) {
        for item in items {
            match item {
                Node::StructDef { name, fields, .. } => {
                    let names = fields.iter().map(|f| f.name.clone()).collect();
                    let schema = (names, fields.iter().map(|f| f.ty.clone()).collect());
                    let known = self.structs.entry(name.clone());
                    known
                        .and_modify(|old| {
                            if old.as_ref() != Some(&schema) {
                                *old = None;
                            }
                        })
                        .or_insert(Some(schema));
                }
                Node::EnumDef { name, variants, .. } => {
                    for variant in variants {
                        let key = format!("{name}::{}", variant.name);
                        let payload = (variant.field_names.clone(), variant.payload.clone());
                        self.payloads.insert(key, payload);
                    }
                }
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }

    /// The schema of `name`: of the module `owner` first, for a name with several layouts.
    fn fields(&self, name: &str, owner: Option<&str>) -> Option<Fields> {
        let own = owner.map(|owner| format!("{owner}.{name}"));
        crate::ir::with_global_enums(|g| {
            let qualified = |key: &str| g.qualified_structs.get(key).cloned();
            let found = own
                .as_deref()
                .and_then(qualified)
                .or_else(|| qualified(name));
            let found = found.or_else(|| qualified(&format!("crate.{name}")));
            found
                .or_else(|| self.structs.get(name).cloned().flatten())
                .or_else(|| g.structs.get(name).cloned())
        })
    }

    fn payload(&self, path: &str) -> Option<(Vec<TypeAnn>, Vec<String>)> {
        if let Some((names, types)) = self.payloads.get(path) {
            return Some((types.clone(), names.clone()));
        }
        crate::ir::with_global_enums(|g| {
            #[cfg(feature = "cross-module-imports")]
            if let Some(types) = g.qualified.payload_types.get(path) {
                let names = g.qualified.struct_field_names.get(path);
                return Some((types.clone(), names.cloned().unwrap_or_default()));
            }
            let types = g.payload_types.get(path)?;
            let names = g.struct_field_names.get(path).cloned();
            Some((types.clone(), names.unwrap_or_default()))
        })
    }
}
