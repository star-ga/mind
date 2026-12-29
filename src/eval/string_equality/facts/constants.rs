// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! What the pass asks of the whole module about constants: the fact of each one, and that no method changes one.
//!
//! `K.push(1)` on a constant list is refused by what the method means: the one of std that changes
//! a text or a list where it stands. A method of an `impl` of the program, also of an import,
//! says itself what it does, whatever its name is.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use super::super::borders::refused;
use super::super::kinds::Num;
use super::super::{Refused, RefusedKind, loads_memory};
use super::{Decls, Env, Fact, fn_key, merge};
use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::eval::int_types::above_i64;
use crate::eval::string_record::std_method::stays;
use crate::parser::unit_variants::root;
use crate::type_checker::lowering_refusals::COLLECTION_MUTATORS;

/// Does `method` change a text (`string`) or a list, a map or a set of std where it stands?
fn changes(kind: &str, method: &str) -> bool {
    match (kind, method) {
        ("string", _) => matches!(method, "push_byte" | "push_str" | "push_i64"),
        (_, "set" | "pop" | "remove" | "clear" | "append" | "extend" | "insert_str") => true,
        _ => COLLECTION_MUTATORS.contains(&method),
    }
}

fn name_of(node: &Node) -> Option<&str> {
    match node {
        Node::Lit(Literal::Ident(name), _) => Some(name),
        Node::Paren(inner, _) => name_of(inner),
        _ => None,
    }
}

pub(super) struct Constants {
    /// The names of the constants of the module.
    names: BTreeSet<String>,
    /// Does the module load from an address or store at one itself?
    loads: bool,
    /// The method calls on a constant of a function (`SourceSpelling::on_const`).
    calls: BTreeMap<(usize, usize), String>,
    /// The decimal literals above the largest `i64` (`SourceSpelling::whole_numbers`).
    whole: HashSet<(usize, i64)>,
}

impl Constants {
    pub(super) fn of(module: &Module) -> Self {
        let mut names = BTreeSet::new();
        let mut pending: Vec<&Node> = module.items.iter().collect();
        while let Some(item) = pending.pop() {
            match item {
                Node::Const { name, .. } => drop(names.insert(fn_key(name).to_string())),
                Node::Block { stmts, .. } => pending.extend(stmts),
                _ => {}
            }
        }
        let calls = module.spelling.on_const.clone();
        Self {
            names,
            loads: loads_memory(module),
            calls,
            whole: module.spelling.whole_numbers.iter().copied().collect(),
        }
    }
}

impl Decls {
    /// Does the module load from an address or store at one itself?
    pub(in super::super) fn loads(&self) -> bool {
        self.constants.loads
    }

    /// Is `node` a literal above the largest `i64` in base 16, 8 or 2? It writes the 64 bits of an
    /// `i64`, and a decimal one is the number.
    pub(in super::super) fn writes_bits(&self, node: &Node) -> bool {
        let whole =
            |span: &crate::ast::Span, word| self.constants.whole.contains(&(span.end(), word));
        match node {
            Node::Paren(inner, _) => self.writes_bits(inner),
            Node::Lit(Literal::Int(word), span) => above_i64(node) && !whole(span, *word),
            _ => false,
        }
    }

    /// The fact of the constant `name` of another file, where the files of a folder are checked and
    /// `project_consts` is empty.
    #[cfg(feature = "cross-module-imports")]
    fn far_constant(&self, name: &str) -> Option<Fact> {
        let project = super::super::project::active_modules()?;
        let mut items = project.modules.iter().flat_map(|(_, module)| &module.items);
        items.find_map(|item| match item {
            Node::Const {
                name: own,
                ty,
                value,
                ..
            } if own == name => Some(self.let_fact(ty.as_ref(), value, &Env::default())),
            _ => None,
        })
    }

    #[cfg(not(feature = "cross-module-imports"))]
    fn far_constant(&self, _name: &str) -> Option<Fact> {
        None
    }

    /// The refusal of `node`, a method call that changes a constant or a part of one.
    pub(in super::super) fn change_of_constant(&self, node: &Node, env: &Env) -> Option<Refused> {
        let Node::MethodCall {
            receiver,
            method,
            span,
            ..
        } = node
        else {
            return None;
        };
        if !changes("string", method) && !changes("array", method) {
            return None;
        }
        let name = match self.constants.calls.get(&(span.start(), span.end())) {
            Some(name) => name,
            None => root(receiver).filter(|name| {
                let import =
                    || self.project_consts.contains_key(*name) || self.far_constant(name).is_some();
                !env.contains_key(*name) && (self.constants.names.contains(*name) || import())
            })?,
        };
        let fact = match self.value_fact(receiver, env) {
            Fact::Unknown | Fact::Any => self.far_constant(name_of(receiver)?)?,
            fact => fact,
        };
        let (kind, prefixes): (_, &[&str]) = match fact {
            Fact::Str(_) => ("string", &["string"]),
            Fact::Elems(..) | Fact::Vec(_) => ("array", &["array", "vec", "set"]),
            Fact::Map(..) => ("map", &["map"]),
            _ => return None,
        };
        let mut own = prefixes.iter().map(|of| format!("{of}_{method}"));
        let of_impl = own.any(|name| self.impls.contains(&name)) && !stays(kind, method);
        (changes(kind, method) && !of_impl)
            .then(|| refused(RefusedKind::Constant, *span, name.to_string()))
    }

    /// The fact of a constant with this type and value. One without a written type that writes 64 bits
    /// (`writes_bits`), or that is the name of such a one, takes the type of its place as the literal
    /// does: beside an `i64` it is one, and beside a `u64` too.
    fn const_fact(&self, ty: Option<&TypeAnn>, value: &Node, empty: &Env) -> Fact {
        let bits = Fact::number(Num::WIDE);
        let of_bits = || {
            self.writes_bits(value)
                || name_of(value).is_some() && self.value_fact(value, empty).is_exactly(&bits)
        };
        match ty {
            None if of_bits() => bits,
            ty => self.let_fact(ty, value, empty),
        }
    }

    /// The facts of the module-level bindings `globals`, whose values read `known`.
    pub(super) fn const_facts(
        &mut self,
        globals: &[&Node],
        known: BTreeMap<String, Option<Fact>>,
        empty: &Env,
    ) -> BTreeMap<String, Option<Fact>> {
        self.consts = known;
        let mut consts = BTreeMap::new();
        for item in globals {
            let (name, fact) = match item {
                Node::Const {
                    name, ty, value, ..
                } => (name, self.const_fact(ty.as_ref(), value, empty)),
                Node::Let {
                    name, ann, value, ..
                } => (name, self.let_fact(ann.as_ref(), value, empty)),
                Node::ExternConst { name, ty, .. } => (name, self.typed_fact(ty)),
                _ => continue,
            };
            merge(&mut consts, fn_key(name), Some(fact));
        }
        consts
    }
}
