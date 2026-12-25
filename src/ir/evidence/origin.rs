// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! `evidence_chain.origins`: where each function comes from that the body calls and does
//! not hold. These lines go when `mindc` asks the classifier that is written in MIND.
//!
//! The text is one entry `<name> <origin>` for each such function, sorted by the bytes of
//! the name, joined by `,`. An origin is `std.<module>` (the bundled std of the compiler
//! that `evidence_chain.toolchain` names), `runtime` (its runtime, for a name that a program
//! can define too), `project:<module>`, `other:std.<module>` (a std text that is not the
//! bundled one) or `unknown`. The entry `+native_sources linked:<n>` counts the C files and
//! the libraries that the program links. The names are derived from the hashed body; the origins are a
//! statement of the producer, and only a signature covers them.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use super::reach::{called_names, calls, held_names};
#[cfg(feature = "std-surface")]
use crate::ast::ExternBinding;
use crate::intrinsics::intrinsic_determinism;
use crate::ir::{IRModule, Instr, instr_bodies};

/// Function name to origin.
pub type Origins = BTreeMap<String, String>;

/// The entry for linked C files and libraries. No name of a program has a `+`.
pub const LINKED: &str = "+native_sources";

/// Each callee that needs no body, with the letters for its result and for each argument.
pub(crate) fn roles() -> &'static BTreeMap<&'static str, &'static str> {
    static ROLES: OnceLock<BTreeMap<&'static str, &'static str>> = OnceLock::new();
    ROLES.get_or_init(|| {
        let table = include_str!("address_roles.txt").lines();
        let rows = table.filter(|line| !line.starts_with('#'));
        let cells = rows.filter_map(|line| line.split_once(' '));
        cells
            .flat_map(|(row, names)| names.split(' ').map(move |name| (name, row)))
            .collect()
    })
}

/// Whether `name` is a callee that the compiler or its runtime supplies: a row of the
/// intrinsic table, or one of the names that lowering makes itself (a row of the roles).
pub fn is_ours(name: &str) -> bool {
    intrinsic_determinism(name).is_some() || roles().contains_key(name)
}

/// Whether a program can define a function with this name of ours: no `__mind_` name.
pub fn is_shared(name: &str) -> bool {
    is_ours(name) && !name.starts_with("__mind_")
}

/// The functions that `module` calls, does not hold and does not declare, and that are
/// not ours. A conversion is ours with one value.
pub fn outside_names(module: &IRModule) -> BTreeSet<String> {
    let held = held_names(module);
    let ours = |n: &str, args| is_ours(n) && (args == 1 || !n.starts_with("__mind_conv_"));
    calls(&module.instrs, |n, args| {
        !held.contains(n) && !ours(n, args)
    })
}

/// Each function that needs an entry, with the origin when nothing is known of the program.
pub fn bare_origins(module: &IRModule) -> Origins {
    let held = held_names(module);
    let shared = calls(&module.instrs, |n, _| !held.contains(n) && is_shared(n));
    let shared = shared.into_iter().map(|n| (n, "runtime".into()));
    let outside = outside_names(module).into_iter();
    let bound = bound_libraries(&module.instrs);
    let linked = (!bound.is_empty()).then(|| (LINKED.into(), format!("linked:{}", bound.len())));
    shared
        .chain(outside.map(|n| (n, "unknown".into())))
        .chain(linked)
        .collect()
}

/// The libraries that an extern record of the body binds: code outside of the file that the
/// program links, whatever its origins say.
fn bound_libraries(instrs: &[Instr]) -> BTreeSet<&str> {
    let mut out = BTreeSet::new();
    let mut todo = vec![instrs];
    while let Some(stream) = todo.pop() {
        for instr in stream {
            out.extend(bound_library(instr));
            todo.extend(instr_bodies(instr));
        }
    }
    out
}

#[cfg(feature = "std-surface")]
fn bound_library(instr: &Instr) -> Option<&str> {
    match instr {
        Instr::ExternFnDecl {
            binding: ExternBinding::Library(library),
            ..
        } => Some(library),
        _ => None,
    }
}

#[cfg(not(feature = "std-surface"))]
fn bound_library(_instr: &Instr) -> Option<&str> {
    None
}

/// The entries whose code a reader of the file can not judge: all but the runtime, and std
/// when it is followed.
pub fn unread(origins: &Origins, std: bool) -> Origins {
    let read = |o: &str| o == "runtime" || std && o.starts_with("std.");
    let open = origins.iter().filter(|(_, o)| !read(o));
    open.map(|(n, o)| (n.clone(), o.clone())).collect()
}

/// The text of the key.
pub fn origins_text(origins: &Origins) -> String {
    let entries: Vec<String> = origins.iter().map(|(n, o)| format!("{n} {o}")).collect();
    entries.join(",")
}

/// The origins in `text`, or why they are not those of `module`: exactly one sorted entry
/// for each of [`bare_origins`], and at most one for the linked files. A called `__mind_`
/// name can have an entry too: then the call reaches other code with that name.
pub fn read_origins(text: &str, module: &IRModule) -> Result<Origins, String> {
    let shown = |s: &str| s.chars().take(80).collect::<String>();
    let (held, called) = (held_names(module), called_names(&module.instrs));
    let mut out = Origins::new();
    for entry in text.split(',') {
        match entry.split_once(' ').filter(|(n, o)| is_origin(n, o)) {
            Some((name, origin))
                if name == LINKED || called.contains(name) && !held.contains(name) =>
            {
                out.insert(name.into(), origin.into());
            }
            Some(_) => return Err(format!("{:?} is no call out of the body", shown(entry))),
            None => return Err(format!("entry {:?} is malformed", shown(entry))),
        }
    }
    let mut names = bare_origins(module).into_keys();
    if let Some(name) = names.find(|n| !out.contains_key(n)) {
        return Err(format!("the called function {:?} is missing", shown(&name)));
    }
    match origins_text(&out) == text {
        true => Ok(out),
        false => Err("an entry is double or not sorted".into()),
    }
}

fn is_origin(name: &str, origin: &str) -> bool {
    if name == LINKED {
        let number = |n: &str| n.bytes().all(|b| b.is_ascii_digit()) && !n.starts_with('0');
        let n = origin.strip_prefix("linked:");
        return n.is_some_and(|n| !n.is_empty() && number(n));
    }
    let std = origin.strip_prefix("other:").unwrap_or(origin);
    let module = std.strip_prefix("std.").or(origin.strip_prefix("project:"));
    origin == "unknown"
        || origin == "runtime" && is_shared(name)
        || module.is_some_and(|m| !m.is_empty() && m.bytes().all(|b| b.is_ascii_graphic()))
}
