// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The reading side of the type records. The bytes are from outside: nothing is
//! built from them before its size is charged to the budget of the parse.
//!
//! The key of a function inside of functions holds the names of all of them, so a
//! small file with one long name and many levels has keys of many GB. Keys are built
//! for the records only, and a module with a record is refused when the keys of all
//! its functions are more than the budget, for the emitter builds each of them. The
//! emitter also writes a record behind each function that its table knows, so each
//! of them must hold it here: else one record is written again as often as a name is.

use super::super::Mic3Error;
#[cfg(feature = "std-surface")]
use super::{PREFIX, Signature, Table, bodies_mut, key_of, record, written};
use crate::ir::IRModule;
#[cfg(feature = "std-surface")]
use crate::ir::Instr;

/// Charge `bytes` of decoded output to the budget of the parse.
pub(in crate::ir::compact::v3) type Charge = fn(usize) -> Result<(), Mic3Error>;

/// The most characters of a name or a text that a refusal shows.
#[cfg(feature = "std-surface")]
const SHOWN: usize = 80;

#[cfg(feature = "std-surface")]
fn shown(text: &str) -> String {
    match text.char_indices().nth(SHOWN) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text.to_string(),
    }
}

#[cfg(feature = "std-surface")]
fn refuse(function: &str, what: &str) -> Mic3Error {
    Mic3Error {
        message: format!("type record `{PREFIX}{}` {what}", shown(function)),
    }
}

#[cfg(feature = "std-surface")]
fn too_large(function: &str) -> Mic3Error {
    Mic3Error {
        message: format!(
            "the types of `{}` unfold to more than the file can mean",
            shown(function)
        ),
    }
}

/// The names of the functions around one instruction, without a copy of them.
#[cfg(feature = "std-surface")]
struct Scope<'a> {
    outer: Option<&'a Scope<'a>>,
    name: &'a str,
    /// The length of the key that `key_of` gives for this chain.
    len: usize,
}

#[cfg(feature = "std-surface")]
impl<'a> Scope<'a> {
    fn inside(outer: Option<&'a Scope<'a>>, name: &'a str) -> Self {
        let len = match outer.map_or(0, |s| s.len) {
            0 => name.len(),
            held => held.saturating_add(1 + name.len()),
        };
        Scope { outer, name, len }
    }

    /// The key as `key_of` writes it, built in one piece.
    fn key(&self) -> String {
        let mut names = vec![self.name];
        let mut at = self.outer;
        while let Some(scope) = at {
            names.push(scope.name);
            at = scope.outer;
        }
        let mut key = String::with_capacity(self.len);
        for name in names.into_iter().rev() {
            if !key.is_empty() {
                key.push(' ');
            }
            key.push_str(name);
        }
        key
    }
}

#[cfg(feature = "std-surface")]
struct Reading<'m> {
    table: &'m mut Table,
    structs: &'m std::collections::BTreeMap<String, Vec<String>>,
    charge: Charge,
    /// The length of all keys, of the functions with and without a record.
    keys: usize,
    /// The first function that has a record.
    first: Option<String>,
}

#[cfg(feature = "std-surface")]
impl Reading<'_> {
    /// Read each record of `list` and of the lists inside of it.
    fn take_list(&mut self, list: &mut [Instr], scope: Option<&Scope>) -> Result<(), Mic3Error> {
        // The place of the record that the function before it has taken.
        let mut taken = None;
        for at in 0..list.len() {
            let (head, tail) = list.split_at_mut(at + 1);
            let instr = &mut head[at];
            if let Instr::FnDef {
                name, params, body, ..
            } = instr
            {
                let here = Scope::inside(scope, name);
                self.keys = self.keys.saturating_add(here.len);
                self.take_list(body, Some(&here))?;
                if let Some(next @ Instr::ExternFnDecl { name: decl, .. }) = tail.first() {
                    if decl.strip_prefix(PREFIX) == Some(here.name) {
                        self.declare(next, &here, params.len())?;
                        taken = Some(at + 1);
                    }
                }
            } else if let Instr::ExternFnDecl { name, .. } = instr {
                if let Some(function) = name.strip_prefix(PREFIX) {
                    if taken != Some(at) {
                        return Err(refuse(function, "names no function directly before it"));
                    }
                }
            }
            for body in bodies_mut(instr).into_iter().flatten() {
                self.take_list(body, scope)?;
            }
        }
        Ok(())
    }

    /// Remove each record. A function that the table knows and that has none is
    /// refused: the emitter would write one for it, as long as the first one.
    fn strip(&self, list: &mut Vec<Instr>, scope: Option<&Scope>) -> Result<(), Mic3Error> {
        for at in 0..list.len() {
            let (head, tail) = list.split_at_mut(at + 1);
            let instr = &mut head[at];
            if let Instr::FnDef {
                name, params, body, ..
            } = instr
            {
                let here = Scope::inside(scope, name);
                self.strip(body, Some(&here))?;
                let own = matches!(tail.first(), Some(Instr::ExternFnDecl { name: decl, .. })
                    if decl.strip_prefix(PREFIX) == Some(here.name));
                let known = !own && {
                    let signature = self.table.get(&here.key());
                    signature.is_some_and(|(types, _)| types.len() == params.len())
                };
                if known {
                    return Err(refuse(here.name, "is not on each function of that name"));
                }
            }
            for body in bodies_mut(instr).into_iter().flatten() {
                self.strip(body, scope)?;
            }
        }
        list.retain(
            |instr| !matches!(instr, Instr::ExternFnDecl { name, .. } if name.starts_with(PREFIX)),
        );
        Ok(())
    }

    /// Put the signature of the record of one function into the table.
    fn declare(&mut self, decl: &Instr, here: &Scope, arity: usize) -> Result<(), Mic3Error> {
        let name = here.name;
        // A name of a source is not empty and holds no space, which parts the keys.
        if name.is_empty() || name.contains(' ') {
            return Err(refuse(name, "is on a name that no source gives"));
        }
        (self.charge)(here.len).map_err(|_| too_large(name))?;
        let signature = self.signature(decl, name, arity)?;
        let key = here.key();
        if self.table.get(&key).is_some_and(|old| *old != signature) {
            return Err(refuse(name, "has two different type lists"));
        }
        self.table.insert(key, signature);
        self.first.get_or_insert_with(|| shown(name));
        Ok(())
    }

    /// The signature of one record that stands directly after `function`.
    fn signature(
        &self,
        decl: &Instr,
        function: &str,
        arity: usize,
    ) -> Result<Signature, Mic3Error> {
        let Instr::ExternFnDecl {
            param_types,
            ret_type,
            is_varargs,
            vararg_hints,
            callconv,
            binding,
            ..
        } = decl
        else {
            return Err(refuse(function, "is not a declaration"));
        };
        if *is_varargs
            || !vararg_hints.is_empty()
            || *callconv != crate::ast::CallConv::C
            || *binding != crate::ast::ExternBinding::Base
        {
            return Err(refuse(function, "holds more than types"));
        }
        if param_types.len() != arity {
            let what = format!(
                "holds {} parameter types, the function has {arity} parameters",
                param_types.len()
            );
            return Err(refuse(function, &what));
        }
        if param_types.iter().chain(ret_type).all(|t| t == "i64") {
            return Err(refuse(function, "holds no type other than i64"));
        }
        let type_of = |text: &String| {
            written::read(text, self.structs, self.charge).map_err(|refused| match refused {
                written::Refused::Size => too_large(function),
                written::Refused::Form => Mic3Error {
                    message: format!(
                        "the types of `{}` are no types: `{}`",
                        shown(function),
                        shown(text)
                    ),
                },
            })
        };
        let params = param_types.iter().map(type_of).collect::<Result<_, _>>()?;
        Ok((params, ret_type.as_ref().map(type_of).transpose()?))
    }
}

#[cfg(feature = "std-surface")]
pub(super) fn take(module: &mut IRModule, charge: Charge) -> Result<(), Mic3Error> {
    let mut reading = Reading {
        table: &mut module.fn_signatures,
        structs: &module.struct_defs,
        charge,
        keys: 0,
        first: None,
    };
    reading.take_list(&mut module.instrs, None)?;
    if let Some(first) = reading.first.clone() {
        charge(reading.keys).map_err(|_| too_large(&first))?;
        reading.strip(&mut module.instrs, None)?;
    }
    Ok(())
}

impl IRModule {
    /// The functions that hold a parameter or a result value and have no type record.
    /// The last value of a function with no written result is a result value too. A
    /// compiler up to 0.10.8 writes no record, so this check does not state the types
    /// of such a function.
    pub fn signatures_without_types(&self) -> usize {
        fn count(
            module: &IRModule,
            instrs: &[crate::ir::Instr],
            scope: &str,
            twins: &super::Keys,
        ) -> usize {
            let mut n = 0;
            for instr in instrs {
                #[cfg_attr(not(feature = "std-surface"), allow(unused_mut))]
                let mut inner = scope;
                #[cfg(feature = "std-surface")]
                let key;
                if let crate::ir::Instr::FnDef {
                    name,
                    params,
                    ret_id,
                    ..
                } = instr
                {
                    // With an empty table no function has a record, and no key is built.
                    #[cfg(feature = "std-surface")]
                    let typed = !module.fn_signatures.is_empty() && {
                        key = key_of(scope, name);
                        inner = &key;
                        !twins.contains(&key)
                            && record(&module.fn_signatures, &key, name, params.len()).is_some()
                    };
                    #[cfg(not(feature = "std-surface"))]
                    let typed = {
                        let _ = (name, module, twins);
                        false
                    };
                    n += usize::from((!params.is_empty() || ret_id.is_some()) && !typed);
                }
                for body in crate::ir::instr_bodies(instr) {
                    n += count(module, body, inner, twins);
                }
            }
            n
        }
        #[cfg(feature = "std-surface")]
        let twins = if self.fn_signatures.is_empty() {
            super::Keys::new()
        } else {
            super::silent(&self.instrs, &self.fn_signatures)
        };
        #[cfg(not(feature = "std-surface"))]
        let twins = super::Keys::new();
        count(self, &self.instrs, "", &twins)
    }
}
