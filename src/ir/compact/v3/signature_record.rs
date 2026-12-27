// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The type record of a function: the declaration `fn <name>` directly after its
//! `FnDef`, written for each function whose signature has a type other than i64.
//! It puts the declared types into the hashed bytes with no new opcode and no new
//! version. A compiler up to 0.10.8 writes none, so a missing record states no type.
//!
//! The record is wire content only. The emitter makes it from
//! `IRModule::fn_signatures` and the parser puts it back there, so no pass reads it
//! as a foreign function. A function inside of a function has the table key
//! `outer inner`: a source name holds no space. `read` takes the records back.

use std::borrow::Cow;

use super::Mic3Error;
use crate::ir::IRModule;
#[cfg(feature = "std-surface")]
use crate::{
    ast::{Node, Param, TypeAnn},
    doc::render_type,
    ir::Instr,
    type_checker::nerve_walk::for_each_child,
};

#[cfg(feature = "std-surface")]
const PREFIX: &str = "fn ";

mod read;
#[cfg(feature = "std-surface")]
mod written;

#[cfg(feature = "std-surface")]
mod types;
#[cfg(feature = "std-surface")]
use types::{Signature, Table, declare, wire_key};
/// Keys of functions.
type Keys = std::collections::BTreeSet<String>;

/// The record of the function `name` with `arity` parameters, when its signature has
/// a type other than i64.
#[cfg(feature = "std-surface")]
fn record(table: &Table, key: &str, name: &str, arity: usize) -> Option<Instr> {
    let (params, ret) = table.get(&wire_key(key)).or_else(|| table.get(key))?;
    let plain = params
        .iter()
        .chain(ret)
        .all(|t| matches!(t, TypeAnn::ScalarI64));
    (!plain && params.len() == arity).then(|| Instr::ExternFnDecl {
        name: format!("{PREFIX}{name}"),
        param_types: params.iter().map(render_type).collect(),
        ret_type: ret.as_ref().map(render_type),
        is_varargs: false,
        vararg_hints: Vec::new(),
        callconv: crate::ast::CallConv::C,
        binding: crate::ast::ExternBinding::Base,
    })
}

#[cfg(feature = "std-surface")]
fn key_of(scope: &str, name: &str) -> String {
    if scope.is_empty() {
        name.to_string()
    } else {
        format!("{scope} {name}")
    }
}

#[cfg(feature = "std-surface")]
fn bodies_mut(instr: &mut Instr) -> [Option<&mut Vec<Instr>>; 3] {
    match instr {
        Instr::While {
            cond_instrs, body, ..
        } => [Some(cond_instrs), Some(body), None],
        Instr::If {
            cond_instrs,
            then_instrs,
            else_instrs,
            ..
        } => [Some(cond_instrs), Some(then_instrs), Some(else_instrs)],
        Instr::Region { body, .. } => [Some(body), None, None],
        _ => [None, None, None],
    }
}

/// Put each key of a function of `list` into `seen`, and one that is there into `twins`:
/// a name that two functions have does not say which types a record would state.
#[cfg(feature = "std-surface")]
fn keys(list: &[Instr], scope: &str, seen: &mut Keys, twins: &mut Keys) {
    for instr in list {
        let mut inner = scope.to_string();
        if let Instr::FnDef { name, .. } = instr {
            inner = key_of(scope, name);
            if !seen.insert(inner.clone()) {
                twins.insert(inner.clone());
            }
        }
        for body in crate::ir::instr_bodies(instr) {
            keys(body, &inner, seen, twins);
        }
    }
}

#[cfg(feature = "std-surface")]
fn twins_of(list: &[Instr]) -> Keys {
    let (mut seen, mut twins) = (Keys::new(), Keys::new());
    keys(list, "", &mut seen, &mut twins);
    twins
}

#[cfg(feature = "std-surface")]
fn insert(list: &mut Vec<Instr>, scope: &str, table: &Table, twins: &Keys) {
    let mut out = Vec::with_capacity(list.len());
    for mut instr in std::mem::take(list) {
        let mut after = None;
        if let Instr::FnDef {
            name, params, body, ..
        } = &mut instr
        {
            let key = key_of(scope, name);
            insert(body, &key, table, twins);
            after = (!twins.contains(&key))
                .then(|| record(table, &key, name, params.len()))
                .flatten();
        }
        for body in bodies_mut(&mut instr).into_iter().flatten() {
            insert(body, scope, table, twins);
        }
        out.push(instr);
        out.extend(after);
    }
    *list = out;
}

/// The instruction stream as the wire holds it.
pub(super) fn with_records(module: &IRModule) -> Cow<'_, [crate::ir::Instr]> {
    #[cfg(feature = "std-surface")]
    {
        let typed = |(params, ret): &Signature| {
            let mut all = params.iter().chain(ret);
            all.any(|t| !matches!(t, TypeAnn::ScalarI64))
        };
        if module.fn_signatures.values().any(typed) {
            let mut instrs = module.instrs.clone();
            let twins = silent(&instrs, &module.fn_signatures);
            insert(&mut instrs, "", &module.fn_signatures, &twins);
            return Cow::Owned(instrs);
        }
    }
    Cow::Borrowed(&module.instrs)
}

/// Move each type record out of the decoded stream into the signature table.
pub(super) fn take(module: &mut IRModule, charge: read::Charge) -> Result<(), Mic3Error> {
    #[cfg(feature = "std-surface")]
    {
        read::take(module, charge)?;
        mark_read_twins(module);
    }
    #[cfg(not(feature = "std-surface"))]
    let _ = (module, charge);
    Ok(())
}

/// The key that says: the file holds a record on each of the functions of `key`.
#[cfg(feature = "std-surface")]
fn read_key(key: &str) -> String {
    format!("{key}  ")
}

/// A lowering writes no record for a name of two functions. A file that holds them is
/// written again as it was read.
#[cfg(feature = "std-surface")]
fn mark_read_twins(module: &mut IRModule) {
    if module.fn_signatures.is_empty() {
        return;
    }
    for key in twins_of(&module.instrs) {
        if module.fn_signatures.contains_key(&key) {
            let none = (Vec::new(), None);
            module.fn_signatures.insert(read_key(&key), none);
        }
    }
}

/// The keys of functions that get no record.
#[cfg(feature = "std-surface")]
fn silent(list: &[Instr], table: &Table) -> Keys {
    let mut twins = twins_of(list);
    twins.retain(|key| !table.contains_key(&read_key(key)));
    twins
}

#[cfg(feature = "std-surface")]
fn declare_inner(table: &mut Table, scope: &str, node: &Node) {
    match node {
        Node::FnDef(f, _) if f.type_params.is_empty() => {
            let key = key_of(scope, &f.name);
            declare(table, key.clone(), &f.params, &f.ret_type);
            // A `type` of this body names a type for the functions inside of it.
            let _own = crate::eval::type_aliases::install_body(&f.body);
            for_each_child(node, &mut |child| declare_inner(table, &key, child));
        }
        _ => for_each_child(node, &mut |child| declare_inner(table, scope, child)),
    }
}

impl IRModule {
    /// The signature table of a lowering: the function `name`, and each function
    /// inside of its body under the key `outer inner`, which no call lookup reads.
    #[cfg(feature = "std-surface")]
    pub(crate) fn declare_signature(
        &mut self,
        name: &str,
        params: &[Param],
        ret: &Option<TypeAnn>,
        body: &[Node],
    ) {
        let table = &mut self.fn_signatures;
        declare(table, name.to_string(), params, ret);
        let _own = crate::eval::type_aliases::install_body(body);
        body.iter()
            .for_each(|node| declare_inner(table, name, node));
    }
}
