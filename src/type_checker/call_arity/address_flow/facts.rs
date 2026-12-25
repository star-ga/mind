// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The declarations of the module, the kinds of its written types, and the values that the walk
//! of the parent module follows.

use std::collections::{BTreeMap, BTreeSet};

use super::values::{Handle, Val};
use crate::ast::{EnumVariant, Field, FnDefData, Literal, Node, Span, TypeAnn};
use crate::eval::callees::Callees;
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::{nerve_walk, scalar_class_of_ann};

pub(super) const TEXT: &str = "a text";
pub(super) const RECORD: &str = "a record";
pub(super) const TUPLE: &str = "a tuple";
const VARIANT: &str = "an enum value with parts";
const CONTAINER: &str = "a container";

/// The kind of a written type.
#[derive(Clone)]
pub(super) enum Kind<'a> {
    Number,
    Handle(Handle<'a>),
    /// Another type, or one that is not known.
    Open,
}

#[derive(Clone)]
pub(super) struct Slot<'a> {
    pub(super) name: &'a str,
    pub(super) kind: Kind<'a>,
    pub(super) val: Val<'a>,
    /// The number that the source writes for this name.
    pub(super) written: Option<i64>,
}

/// What a function does with its parameters, one bit for each, and its result.
#[derive(Clone, Default)]
pub(super) struct Summary<'a> {
    /// The parameter itself is printed.
    pub(super) shown: u64,
    /// A number made from the parameter is given out on each way.
    pub(super) made: u64,
    /// The parameter, or a number made from it, is given out on one way only.
    pub(super) some: u64,
    pub(super) read: u64,
    pub(super) used: u64,
    pub(super) ret: Option<Val<'a>>,
}

/// The bit of the parameter `at`; the ones after the 64th are not followed.
pub(super) fn bit(at: usize) -> u64 {
    1u64.checked_shl(at as u32).unwrap_or(0)
}

pub(super) struct Facts<'a> {
    aliases: &'a LocalTypeAliases,
    callees: &'a Callees,
    structs: BTreeMap<&'a str, &'a [Field]>,
    enums: BTreeMap<&'a str, &'a [EnumVariant]>,
    functions: BTreeMap<&'a str, &'a FnDefData>,
    pub(super) consts: Vec<(&'a str, Option<&'a TypeAnn>, &'a Node)>,
}

impl<'a> Facts<'a> {
    pub(super) fn new(
        items: &'a [Node],
        aliases: &'a LocalTypeAliases,
        callees: &'a Callees,
    ) -> Self {
        let mut facts = Facts {
            aliases,
            callees,
            structs: BTreeMap::new(),
            enums: BTreeMap::new(),
            functions: BTreeMap::new(),
            consts: Vec::new(),
        };
        facts.add(items);
        facts
    }

    fn add(&mut self, items: &'a [Node]) {
        for item in items {
            match item {
                Node::FnDef(fd, _) => drop(self.functions.insert(&fd.name, fd)),
                Node::StructDef { name, fields, .. } => drop(self.structs.insert(name, fields)),
                Node::EnumDef { name, variants, .. } => drop(self.enums.insert(name, variants)),
                Node::Const {
                    name, ty, value, ..
                } => self.consts.push((name, ty.as_ref(), value)),
                Node::Block { stmts, .. } => self.add(stmts),
                _ => {}
            }
        }
    }

    pub(super) fn kind(&self, ty: &TypeAnn, type_params: &[String]) -> Kind<'a> {
        // A type parameter hides an alias of its name.
        let own = matches!(ty, TypeAnn::Named(name) | TypeAnn::Generic { name, .. }
            if type_params.contains(name));
        if own {
            return Kind::Open;
        }
        let ty = self.aliases.resolve(ty);
        let name = match &ty {
            TypeAnn::Tuple { elements } if elements.len() > 1 => {
                return Kind::Handle(Handle::new(TUPLE));
            }
            TypeAnn::Named(name) | TypeAnn::Generic { name, .. } => name.as_str(),
            _ => "",
        };
        if self.structs.contains_key(name) {
            return Kind::Handle(self.record(name));
        }
        let what = match (self.enums.get(name), name) {
            (Some(variants), _) if variants.iter().any(|v| !v.payload.is_empty()) => VARIANT,
            (Some(_), _) => return Kind::Open,
            (None, "String" | "string" | "str") => TEXT,
            (None, "Vec" | "Map" | "array" | "map") => CONTAINER,
            (None, "Option" | "Result") => VARIANT,
            _ if scalar_class_of_ann(&ty).is_some() => return Kind::Number,
            _ => return Kind::Open,
        };
        Kind::Handle(Handle::new(what))
    }

    /// The record that a literal of the struct `name` makes, with no field yet.
    pub(super) fn record(&self, name: &str) -> Handle<'a> {
        Handle {
            of: self.structs.get_key_value(name).map(|(name, _)| *name),
            ..Handle::new(RECORD)
        }
    }

    pub(super) fn field(&self, record: &Handle<'a>, field: &str) -> Kind<'a> {
        let fields = record.of.and_then(|name| self.structs.get(name));
        let field = fields.and_then(|fields| fields.iter().find(|f| f.name == field));
        field.map_or(Kind::Open, |field| self.kind(&field.ty, &[]))
    }

    /// Is `on.name()` the read of the field `name`, where that holds a record or a container? No
    /// method stands over the field then, and lowering calls no function.
    pub(super) fn reads_field(&self, on: &Handle<'a>, name: &str) -> bool {
        let plain = |of: &str| {
            self.callees.std_beside_own(of, name).is_none()
                && self.callees.method_over_field(of, name).is_none()
        };
        if let Some(of) = on.of {
            let fields = self.structs.get(of);
            let declared = fields.is_some_and(|all| all.iter().any(|f| f.name == name));
            let record = match self.field(on, name) {
                Kind::Handle(part) => matches!(part.what, RECORD | CONTAINER),
                Kind::Open => true,
                Kind::Number => false,
            };
            return declared && record && plain(of);
        }
        // A record of another file has no name here: each record with such a field must read it.
        let mut known = on.fields.iter().flatten();
        let held = known.any(|(field, val)| {
            *field == name
                && matches!(val, Val::Handle(part) if matches!(part.what, RECORD | CONTAINER))
        });
        let owners: Vec<String> = crate::ir::with_global_enums(|g| {
            let all = g.structs.iter().chain(&g.qualified_structs);
            let with = all.filter(|(_, (names, _))| names.iter().any(|n| n == name));
            with.map(|(owner, _)| owner.clone()).collect()
        });
        held && owners.iter().all(|of| plain(of))
    }

    /// A module without a `main` is a script: its last value is the result.
    pub(super) fn has_main(&self) -> bool {
        self.functions.contains_key("main")
    }

    /// The function of the module that the call at `span` names.
    pub(super) fn own(&self, callee: &str, span: Span) -> Option<&'a FnDefData> {
        #[cfg(feature = "cross-module-imports")]
        {
            use crate::project::active_module_table::{QualifiedFn, lookup_qualified_fn};
            if !matches!(lookup_qualified_fn(span, callee), QualifiedFn::Bare) {
                return None;
            }
        }
        #[cfg(not(feature = "cross-module-imports"))]
        let _ = span;
        self.functions.get(callee).copied()
    }

    /// The function that a call of `method` on the record `on` names.
    pub(super) fn method_of(&self, on: &Val<'a>, method: &str) -> Option<&'a FnDefData> {
        match on {
            // A method of a value of std calls no function of the program.
            Val::Handle(Handle { of: Some(of), .. })
                if self.callees.std_beside_own(of, method).is_none() =>
            {
                self.method(of, method)
            }
            _ => None,
        }
    }

    fn method(&self, of: &str, method: &str) -> Option<&'a FnDefData> {
        let name = format!("{}_{method}", of.to_lowercase());
        self.functions.get(name.as_str()).copied()
    }

    /// The kind of what a variant with parts or a function of another module gives.
    pub(super) fn result(&self, callee: &str, span: Span) -> Kind<'a> {
        if let Some(ret) = self.callees.returns(callee, span) {
            return self.kind(&ret, &[]);
        }
        let parts = |v: &EnumVariant, name| v.name == name && !v.payload.is_empty();
        let made = callee.rsplit_once("::").is_some_and(|(of, name)| {
            let variants = self.enums.get(of);
            variants.is_some_and(|variants| variants.iter().any(|v| parts(v, name)))
        });
        if made || matches!(callee, "Some" | "Ok" | "Err") {
            return Kind::Handle(Handle::new(VARIANT));
        }
        Kind::Open
    }

    /// The functions of the module, each one behind the functions that it calls.
    pub(super) fn callees_first(&self) -> Vec<&'a FnDefData> {
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        for fd in self.functions.values() {
            let mut open = vec![(*fd, false)];
            while let Some((fd, called)) = open.pop() {
                if called {
                    out.push(fd);
                } else if seen.insert(fd.name.as_str()) {
                    open.push((fd, true));
                    fd.body.iter().for_each(|stmt| {
                        nerve_walk::walk(stmt, &mut |node| {
                            open.extend(self.calls(node).into_iter().map(|callee| (callee, false)));
                        });
                    });
                }
            }
        }
        out
    }

    fn calls(&self, node: &Node) -> Vec<&'a FnDefData> {
        match node {
            Node::Call { callee, .. } => {
                Vec::from_iter(self.functions.get(callee.as_str()).copied())
            }
            Node::MethodCall { method, .. } => {
                let structs = self.structs.keys();
                structs.filter_map(|of| self.method(of, method)).collect()
            }
            _ => Vec::new(),
        }
    }
}

pub(super) fn name_of(node: &Node) -> Option<&str> {
    match node {
        Node::Paren(inner, _) => name_of(inner),
        Node::Lit(Literal::Ident(name), _) => Some(name),
        _ => None,
    }
}

pub(super) fn is_number(node: &Node) -> bool {
    match node {
        Node::Paren(inner, _) => is_number(inner),
        Node::Lit(literal, _) => matches!(literal, Literal::Int(_) | Literal::Float(_)),
        _ => false,
    }
}
