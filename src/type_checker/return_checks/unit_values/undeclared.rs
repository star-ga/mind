// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The result of a function that declares none. `fn raw(x: u64) { x }` is built, but no type of its
//! last value reaches the call, which reads it as an `i64`: a large `u64` was below 0, and a `u8` had
//! 64 bits. A call whose value is read keeps the value of 0.10.8 and gets a warning, and release 0.11
//! refuses it, where such a read changes the value or where no line shows its type. An MLIR build of
//! this release refuses a float there: `unbuilt` names it (E2001) in front of an artifact. An `i64`, a
//! `bool`, a text, an enum and a record of them are read rightly and stay. A call that is a statement
//! stays, and so does one in a place whose type is unit.
//
// Rust today; the MIND replacement is the type pass of the self-hosted checker.

mod names;
mod read;
mod values;
#[cfg(feature = "cross-module-imports")]
mod whole;

use std::collections::BTreeMap;

use super::walk::Walk;
use super::{Facts, TYPE_ERR_CODE, nerve_walk};
use crate::ast::{FnDefData, Module, Node, Span};
use crate::diagnostics::{Severity, VALUE_CHANGE_CODE};
use crate::eval::lower::collection_result::{functions, plain_reads};
use crate::type_checker::{Pretty, diag_from_span};
use read::Read;
use values::Values;
#[cfg(feature = "cross-module-imports")]
pub(crate) use whole::whole_powers;

/// Does `def` declare no result and give a value on one of its ways?
fn is_undeclared(facts: &Facts<'_>, def: &FnDefData) -> bool {
    def.ret_type.is_none() && !def.is_test && Walk::gives_value(facts, def)
}

/// The functions of the file that declare no result and give a value that a read as an `i64` changes
/// or may change, under the names of their calls.
struct Found<'f> {
    reads: BTreeMap<String, Read>,
    consts: BTreeMap<&'f str, &'f Node>,
    defs: Vec<(String, &'f FnDefData)>,
}

fn constants<'f>(items: &'f [Node], out: &mut BTreeMap<&'f str, &'f Node>) {
    for item in items {
        match item {
            Node::Const { name, .. } => {
                out.insert(name, item);
            }
            Node::Block { stmts, .. } => constants(stmts, out),
            _ => {}
        }
    }
}

/// What a caller that reads an `i64` does to the value of `def`.
fn read_of<'f, 'a: 'f>(facts: &'f Facts<'a>, def: &'f FnDefData, values: &Values<'f, 'a>) -> Read {
    let mut read = match Walk::ends_in_value(facts, def) {
        true => values.end(&def.body),
        false => Read::Open,
    };
    for stmt in &def.body {
        nerve_walk::walk(stmt, &mut |node| {
            if let Node::Return {
                value: Some(value), ..
            } = node
            {
                read = read.clone().join(values.read(value));
            }
        });
    }
    read.alone()
}

fn find<'f, 'a: 'f>(facts: &'f Facts<'a>, items: &'f [Node]) -> Found<'f> {
    let (mut defs, mut consts) = (Vec::new(), BTreeMap::new());
    functions(items, &mut defs);
    constants(items, &mut consts);
    // The end of a closure has no `;` rule of its own: the lowering writes its `return`.
    let lifted = |def: &FnDefData| def.name.starts_with("__cl");
    let open: Vec<_> = defs
        .iter()
        .filter(|(_, def)| !lifted(def) && is_undeclared(facts, def))
        .collect();
    // One that ends in a call of another one gives the value of that one.
    let mut reads = BTreeMap::new();
    for _ in 0..=open.len() {
        let mut more = BTreeMap::new();
        for (name, def) in &open {
            let read = read_of(facts, def, &Values::of(facts, def, &consts, &reads));
            if read != Read::Right {
                more.insert(name.clone(), read);
            }
        }
        if more == reads {
            break;
        }
        reads = more;
    }
    Found {
        reads,
        consts,
        defs,
    }
}

impl<'f> Found<'f> {
    /// What each call of a function whose argument decides gives, by the place of the call.
    fn by_argument<'a: 'f>(&'f self, facts: &'f Facts<'a>) -> BTreeMap<(usize, usize), Read> {
        let mut calls = BTreeMap::new();
        let decided = |read: &Read| matches!(read, Read::Generic(..));
        if !self.reads.values().any(decided) {
            return calls;
        }
        for (_, caller) in &self.defs {
            let values = Values::of(facts, caller, &self.consts, &self.reads);
            for stmt in &caller.body {
                nerve_walk::walk(stmt, &mut |node| {
                    let Node::Call { callee, args, span } = node else {
                        return;
                    };
                    let read = self.reads.get(callee).filter(|read| decided(read));
                    let def = self.defs.iter().find(|(name, _)| name == callee);
                    if let Some((read, (_, def))) = read.zip(def) {
                        let given = values.argument(read, def, args);
                        calls.insert((span.start(), span.end()), given);
                    }
                });
            }
        }
        calls
    }
}

/// Warn of each read of a function that declares no result and gives a value of another type than an
/// `i64`, or one whose type is not seen.
pub(super) fn check(
    facts: &Facts<'_>,
    module: &Module,
    src: &str,
    file: Option<&str>,
    errs: &mut Vec<Pretty>,
) {
    let found = find(facts, &module.items);
    let names = found.reads.keys().cloned().collect();
    let reads = plain_reads(module, names, &|name, of, _| far(name, of) != Read::Right);
    if reads.is_empty() {
        return;
    }
    let dropped = Walk::dropped(facts, &module.items);
    let by_argument = found.by_argument(facts);
    for (name, span) in reads {
        let at = (span.start(), span.end());
        if dropped.contains(&at) {
            continue;
        }
        let of = qualifier(module, span);
        let read = match found.reads.get(&name).filter(|_| of.is_none()) {
            Some(Read::Generic(..)) => by_argument.get(&at).cloned().unwrap_or(Read::Unseen),
            Some(read) => read.clone(),
            None => far(&name, of),
        };
        errs.extend(report(&name, &read, src, file, span));
    }
}

/// What the warning says of a float: a function that declares no result gives an `i64` in a build.
const NO_BUILD: &str = ", which an MLIR build refuses";
/// How the warning ends, and how the refusal of an MLIR build ends in its place.
const LATER: &str = "release 0.11 refuses it (E2001)";
const NOW: &str = "this release builds no float there";

/// The warning for a call of `name` at `span` that gives a value with `read`.
fn report(name: &str, read: &Read, src: &str, file: Option<&str>, span: Span) -> Option<Pretty> {
    let says = match read {
        Read::Right | Read::Open => return None,
        Read::Changed(ty) => {
            let of = ty.as_ref().map(|ty| format!("the type `{ty}`"));
            let (of, ty) = (of.as_deref(), ty.as_deref());
            let float = if ty.is_some_and(is_float) {
                NO_BUILD
            } else {
                ""
            };
            format!(
                "`{name}`, which declares no result, gives a value of {}{float}: write the type of \
                 its result, `fn {name}(..) -> {}`, or drop the value that ends it",
                of.unwrap_or("another type"),
                ty.unwrap_or("TYPE")
            )
        }
        Read::Unseen | Read::Generic(..) => format!(
            "`{name}` declares no result: no line shows the type of its value; write it, as in \
             `fn {name}(..) -> i64`"
        ),
    };
    let text = format!("this call reads an `i64`, and the function {says}; {LATER}");
    let mut warning = diag_from_span(src, file, text, span, VALUE_CHANGE_CODE);
    warning.severity = Severity::Warning;
    Some(warning)
}

/// The refusals (E2001) of an MLIR build among the reports of the type check: one for each read of a
/// float from a function that declares no result. 0.10.8 built one where a list, an `Option` or a map
/// of floats held whole numbers, and ended in an error of the MLIR tools for a real float.
pub(crate) fn unbuilt(found: &[Pretty]) -> Vec<Pretty> {
    let floats = found.iter().filter(|d| d.message.contains(NO_BUILD));
    let refuse = |warning: &Pretty| Pretty {
        code: TYPE_ERR_CODE,
        severity: Severity::Error,
        message: warning.message.replace(LATER, NOW),
        ..warning.clone()
    };
    floats.map(refuse).collect()
}

/// The module that is written before the name of the call at `span`.
fn qualifier(module: &Module, span: Span) -> Option<&str> {
    let mut written = module.spelling.call_qualifiers.iter();
    let written = written.find(|(at, _)| *at == span);
    written.map(|(_, of)| of.as_str())
}

/// Is `ty` a float?
fn is_float(ty: &str) -> bool {
    matches!(ty, "f32" | "f64")
}

/// What a read does to the value of the function `name` of another file, written with the module `of`.
#[cfg(feature = "cross-module-imports")]
fn far(name: &str, of: Option<&str>) -> Read {
    let says = |mark: &str| crate::project::active_module_table::function_says(name, of, mark);
    let float = |ty: &&str| says(&format!("{}{ty}", super::UNDECLARED));
    match () {
        () if says(super::UNDECLARED) => Read::Changed(None),
        () if says(super::UNSEEN) => Read::Unseen,
        () => match ["f32", "f64"].into_iter().find(float) {
            Some(ty) => Read::Changed(Some(ty.to_string())),
            None => Read::Right,
        },
    }
}

#[cfg(not(feature = "cross-module-imports"))]
fn far(_: &str, _: Option<&str>) -> Read {
    Read::Right
}

/// What the importers have to know of the functions of `items`: `(f, "=")` for one that declares no
/// result and gives a value that is misread, with the type behind it for a float, `(f, "~")` for one
/// whose value has a type that is not seen, `(f, ".")` for one that gives none and surely comes back.
#[cfg(feature = "cross-module-imports")]
pub(super) fn marks(facts: &Facts<'_>, items: &[Node]) -> Vec<(String, String)> {
    let mark = |read: &Read| match read {
        Read::Changed(Some(ty)) if is_float(ty) => format!("{}{ty}", super::UNDECLARED),
        Read::Changed(_) => super::UNDECLARED.to_string(),
        _ => super::UNSEEN.to_string(),
    };
    let undeclared = find(facts, items).reads.into_iter();
    let mut marks: Vec<_> = undeclared.map(|(name, read)| (name, mark(&read))).collect();
    for ((owner, name), defs) in &facts.fns {
        let unit = facts.unit.contains(&(*owner, *name));
        if owner.is_empty() && unit && defs.iter().all(|def| comes_back(def)) {
            marks.push((name.to_string(), super::COMES_BACK.to_string()));
        }
    }
    marks
}

/// Does each run of `def` come back to its caller? One that calls or loops may not.
#[cfg(feature = "cross-module-imports")]
fn comes_back(def: &FnDefData) -> bool {
    let leaves = |node: &Node| {
        matches!(
            node,
            Node::Call { .. } | Node::MethodCall { .. } | Node::While { .. } | Node::Assert { .. }
        )
    };
    !def.body.iter().any(|stmt| nerve_walk::any(stmt, &leaves))
}

/// Is `name`, called at `span`, a function of another file that gives no value and comes back?
#[cfg(feature = "cross-module-imports")]
pub(super) fn ends_far(module: &Module, name: &str, span: Span) -> bool {
    let of = qualifier(module, span);
    crate::project::active_module_table::function_says(name, of, super::COMES_BACK)
}

#[cfg(not(feature = "cross-module-imports"))]
pub(super) fn ends_far(_: &Module, _: &str, _: Span) -> bool {
    false
}
