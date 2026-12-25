// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Does a function that gives a number end with a store into a collection that is SEEN? The
//! type of the receiver is read from its declarations, in the scope of the line. A receiver
//! that is not seen to be a collection may be a record, whose method gives the number.

use std::collections::BTreeMap;

use crate::ast::{self, Literal, Node, Pattern, TypeAnn};
use crate::eval::type_aliases::LocalTypeAliases;
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;
use crate::type_checker::nerve_walk;

/// The written types of the struct fields and function results of some files. Two declarations
/// of one name that differ say nothing.
#[derive(Default)]
pub(crate) struct Decls {
    fields: BTreeMap<(String, String), Option<TypeAnn>>,
    results: BTreeMap<String, Option<TypeAnn>>,
}

fn note<K: Ord>(map: &mut BTreeMap<K, Option<TypeAnn>>, key: K, ty: Option<TypeAnn>) {
    let seen = map.entry(key).or_insert_with(|| ty.clone());
    if *seen != ty {
        *seen = None;
    }
}

/// The functions of `items` under the names that they are called by: a method of an impl is
/// `type_method`.
pub(crate) fn functions<'a>(items: &'a [Node], out: &mut Vec<(String, &'a ast::FnDefData)>) {
    for item in items {
        match item {
            Node::FnDef(def, _) => out.push((def.name.clone(), def)),
            Node::Block { stmts, .. } => functions(stmts, out),
            Node::ImplBlock {
                type_name, methods, ..
            } => {
                for method in methods {
                    if let Node::FnDef(def, _) = method {
                        let name = format!("{}_{}", type_name.to_lowercase(), def.name);
                        out.push((name, def));
                    }
                }
            }
            _ => {}
        }
    }
}

impl Decls {
    pub(crate) fn add(&mut self, module: &ast::Module) {
        let aliases = LocalTypeAliases::new(&module.items);
        for item in &module.items {
            if let Node::StructDef { name, fields, .. } = item {
                for field in fields {
                    let key = (name.clone(), field.name.clone());
                    note(&mut self.fields, key, Some(aliases.resolve(&field.ty)));
                }
            }
        }
        let mut defs = Vec::new();
        functions(&module.items, &mut defs);
        for (name, def) in defs {
            let result = def.ret_type.as_ref().map(|ty| aliases.resolve(ty));
            note(&mut self.results, name, result);
        }
    }
}

impl Decls {
    /// The result of the functions `name` of the other files of the project. A declaration of this
    /// file stands before them.
    #[cfg(feature = "cross-module-imports")]
    fn far_result(name: &str) -> Option<Option<TypeAnn>> {
        crate::project::active_module_table::with(|table| {
            let table = table?;
            let files = table.exported_fn_candidate_refs(name).into_iter();
            let files = files.filter(|(of, _)| !of.starts_with("std."));
            let all = files.filter_map(|(of, _)| Some(&table.get(of)?.exported_fns));
            let mut all = all.flatten().filter(|f| f.name == name);
            let first = all.next()?.ret_type.as_ref();
            let one = all.all(|f| f.ret_type.as_ref() == first);
            Some(first.filter(|_| one).cloned())
        })
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn far_result(_name: &str) -> Option<Option<TypeAnn>> {
        None
    }

    fn result(&self, name: &str) -> Option<Option<TypeAnn>> {
        let own = self.results.get(name).cloned();
        own.or_else(|| Self::far_result(name))
    }
}

fn is_number(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::ScalarI32
        | TypeAnn::ScalarI64
        | TypeAnn::ScalarU32
        | TypeAnn::ScalarF32
        | TypeAnn::ScalarF64
        | TypeAnn::ScalarBool => true,
        TypeAnn::Named(name) => matches!(
            name.as_str(),
            "i8" | "i16" | "u8" | "u16" | "u32" | "u64" | "usize"
        ),
        _ => false,
    }
}

pub(crate) fn collection(ty: &TypeAnn) -> bool {
    match ty {
        TypeAnn::Ref { target, .. } => collection(target),
        TypeAnn::Array { .. } | TypeAnn::Slice { .. } => true,
        TypeAnn::Generic { name, .. } => matches!(name.as_str(), "array" | "map" | "set" | "Vec"),
        _ => false,
    }
}

/// What is known of a value: its written type, a new collection without one, or nothing.
#[derive(Clone)]
enum Known {
    Type(TypeAnn),
    New,
    Not,
}

type Scope = Vec<(String, Known)>;

/// What the ways of a function end with.
#[derive(Default)]
pub(crate) struct Ends<'a> {
    /// One of them stores into a collection that is seen.
    pub(crate) seen: bool,
    /// The names of the others.
    pub(crate) unseen: Vec<&'a str>,
    /// The names that the other ways call.
    calls: Vec<&'a str>,
    /// One of them is a value, or a line returns one.
    value: bool,
}

impl Ends<'_> {
    /// Has the function no value: does EACH of its ways end in a store, and does no line return
    /// one? `unseen` and `call` say whether a method on a receiver that is not seen, and a
    /// call, is a store too. Only such a function is refused where it is read.
    pub(crate) fn no_value(
        &self,
        unseen: impl Fn(&str) -> bool,
        call: impl Fn(&str) -> bool,
    ) -> bool {
        let ways = self.seen || !self.unseen.is_empty() || !self.calls.is_empty();
        !self.value
            && ways
            && self.unseen.iter().all(|method| unseen(method))
            && self.calls.iter().all(|name| call(name))
    }
}

struct Walk<'d, 'a> {
    decls: &'d Decls,
    aliases: &'d LocalTypeAliases,
    ends: Ends<'a>,
}

/// The ways that end `def`, when it gives a number.
pub(crate) fn ends<'a>(
    decls: &Decls,
    aliases: &LocalTypeAliases,
    def: &'a ast::FnDefData,
) -> Ends<'a> {
    let mut walk = Walk {
        decls,
        aliases,
        ends: Ends::default(),
    };
    let result = def.ret_type.as_ref().map(|ty| aliases.resolve(ty));
    if result.is_some_and(|ty| is_number(&ty)) {
        let params = def.params.iter();
        let mut scope = params
            .map(|p| (p.name.clone(), Known::Type(aliases.resolve(&p.ty))))
            .collect();
        walk.body(&def.body, &mut scope);
        let returns = |n: &Node| matches!(n, Node::Return { value: Some(_), .. });
        walk.ends.value |= def.body.iter().any(|s| nerve_walk::any(s, &returns));
    }
    walk.ends
}

impl<'a> Walk<'_, 'a> {
    fn body(&mut self, stmts: &'a [Node], scope: &mut Scope) {
        let mark = scope.len();
        let Some((last, before)) = stmts.split_last() else {
            self.ends.value = true;
            return;
        };
        for stmt in before {
            match stmt {
                Node::Let {
                    name, ann, value, ..
                } => {
                    let ann = ann.as_ref().map(|ty| self.aliases.resolve(ty));
                    let known = ann.map_or_else(|| self.value(value, scope), Known::Type);
                    scope.push((name.clone(), known));
                }
                Node::LetTuple { names, .. } => {
                    scope.extend(names.iter().map(|name| (name.clone(), Known::Not)));
                }
                _ => {}
            }
        }
        self.last(last, scope);
        scope.truncate(mark);
    }

    fn last(&mut self, node: &'a Node, scope: &mut Scope) {
        match node {
            Node::Paren(inner, _) => self.last(inner, scope),
            Node::Block { stmts, .. } | Node::Region { body: stmts, .. } => self.body(stmts, scope),
            Node::If {
                then_branch,
                else_branch: Some(else_branch),
                ..
            } => {
                self.body(then_branch, scope);
                self.body(else_branch, scope);
            }
            Node::Match { arms, .. } => {
                for arm in arms {
                    let mark = scope.len();
                    bound(&arm.pattern, scope);
                    self.last(&arm.body, scope);
                    scope.truncate(mark);
                }
            }
            Node::MethodCall {
                receiver, method, ..
            } if COLLECTION_MUTATORS.contains(&method.as_str()) => {
                match self.value(receiver, scope) {
                    Known::New => self.ends.seen = true,
                    Known::Type(ty) if collection(&ty) => self.ends.seen = true,
                    _ => self.ends.unseen.push(method),
                }
            }
            Node::MethodCall { method, .. } => self.ends.calls.push(method),
            Node::Call { callee, .. } => self.ends.calls.push(callee),
            _ => self.ends.value = true,
        }
    }

    fn value(&self, node: &Node, scope: &Scope) -> Known {
        let field = |ty: &TypeAnn, name: &str| match ty {
            TypeAnn::Named(of) => {
                let of = of.rsplit('.').next().unwrap_or(of);
                let found = self.decls.fields.get(&(of.to_string(), name.to_string()));
                found.cloned().flatten().map_or(Known::Not, Known::Type)
            }
            _ => Known::Not,
        };
        match node {
            Node::Paren(inner, _) => self.value(inner, scope),
            Node::Lit(Literal::Ident(name), _) => {
                let found = scope.iter().rev().find(|(bound, _)| bound == name);
                found.map_or(Known::Not, |(_, known)| known.clone())
            }
            Node::ArrayLit { .. } | Node::MapLit { .. } | Node::SetLit { .. } => Known::New,
            Node::Call { callee, .. } => match self.decls.result(callee) {
                Some(ty) => ty.map_or(Known::Not, Known::Type),
                None if callee == "map_new" || callee == "set_new" => Known::New,
                None => Known::Not,
            },
            Node::FieldAccess {
                receiver, field: f, ..
            } => match self.value(receiver, scope) {
                Known::Type(TypeAnn::Ref { target, .. }) => field(&target, f),
                Known::Type(ty) => field(&ty, f),
                _ => Known::Not,
            },
            Node::IndexAccess { receiver, .. } => match self.value(receiver, scope) {
                Known::Type(TypeAnn::Array { element, .. } | TypeAnn::Slice { element, .. }) => {
                    Known::Type(*element)
                }
                Known::Type(TypeAnn::Generic { name, args })
                    if name == "array" || name == "Vec" =>
                {
                    args.into_iter().next().map_or(Known::Not, Known::Type)
                }
                _ => Known::Not,
            },
            Node::StructLit { name, .. } => Known::Type(TypeAnn::Named(name.clone())),
            _ => Known::Not,
        }
    }
}

/// The names that `pattern` binds hide the outer ones; their types are not read here.
fn bound(pattern: &Pattern, scope: &mut Scope) {
    match pattern {
        Pattern::Ident(name) => scope.push((name.clone(), Known::Not)),
        Pattern::Tuple(parts) | Pattern::EnumVariant { args: parts, .. } => {
            parts.iter().for_each(|part| bound(part, scope));
        }
        Pattern::EnumStruct { fields, .. } => {
            fields.iter().for_each(|(_, part)| bound(part, scope));
        }
        _ => {}
    }
}

/// The functions of one file that give a number and end, on each way, with a store into a seen
/// collection.
pub(super) fn in_file(module: &ast::Module) -> std::collections::BTreeSet<String> {
    let mut decls = Decls::default();
    decls.add(module);
    let aliases = LocalTypeAliases::new(&module.items);
    let mut defs = Vec::new();
    functions(&module.items, &mut defs);
    let store = |_: &str| false;
    defs.retain(|(_, def)| ends(&decls, &aliases, def).no_value(store, store));
    defs.into_iter().map(|(name, _)| name).collect()
}
