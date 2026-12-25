// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The check of `bind("<soname>")` against the link. A dynamic link takes a name from the first
//! library that has it, whatever the clause says, so a unit whose bound library has a name that an
//! earlier library of the program, or the C runtime of this host, has too gets a warning. The
//! linker itself answers the question: a probe link with `-y <name>` prints the file that defines
//! each name. A library that the probe can not find gives no answer, and its build goes on to the
//! real link.

use super::{BASE_LIBRARIES, EXTERN_BINDING_CODE, UNIT, declared_library_args};
use std::collections::{BTreeMap, BTreeSet};

/// Warn for each name of the open unit that another library gives. A unit that calls no
/// library-bound name runs no linker.
pub(super) fn warn(cc: &str) {
    let bound: Vec<(String, String)> = UNIT.with(|u| {
        u.borrow()
            .iter()
            .flat_map(|unit| unit.bound_calls.iter().cloned())
            .collect()
    });
    if bound.is_empty() {
        return;
    }
    let names: BTreeSet<&str> = bound.iter().map(|(name, _)| name.as_str()).collect();
    let mut libraries: Vec<String> = BASE_LIBRARIES
        .iter()
        .filter_map(|(_, flag)| flag.map(String::from))
        .collect();
    libraries.extend(declared_library_args());
    let linked = definers(cc, &libraries, &names);
    for (name, library) in &bound {
        let only = BTreeSet::from([name.as_str()]);
        let alone = definers(cc, &[format!("-l:{library}")], &only);
        let pair = alone.get(name).zip(linked.get(name));
        if let Some((_, got)) = pair.filter(|(want, got)| !one_file(want, got)) {
            let from = got.rsplit('/').next().unwrap_or(got);
            // deferred: a refusal. The other function may give the same value, and a patch release
            // stops no such program: refuse it in 0.11.
            eprintln!(
                "warning[{EXTERN_BINDING_CODE}]: `{name}` is bound to `{library}`, but the \
                 program takes it from `{from}`, which has the same name and is linked first; \
                 release 0.11 refuses it"
            );
        }
    }
}

/// [`warn`] for a shared-object link. The libraries of this host say nothing about another
/// architecture.
pub(super) fn warn_shared(target_triple: Option<&str>) {
    if target_triple.is_none_or(|t| t.starts_with(std::env::consts::ARCH)) {
        warn(&std::env::var("CC").unwrap_or_else(|_| "cc".to_string()));
    }
}

/// `libgamma.so` is a link to `libgamma.so.1`, so two names can be one library.
fn one_file(one: &str, other: &str) -> bool {
    let real = |path: &str| std::fs::canonicalize(path).ok();
    one == other || real(one).is_some_and(|one| real(other) == Some(one))
}

/// The file that defines each of `names` first, in a link of only `libraries`.
fn definers(cc: &str, libraries: &[String], names: &BTreeSet<&str>) -> BTreeMap<String, String> {
    let mut found = BTreeMap::new();
    let Ok(folder) = tempfile::tempdir() else {
        return found;
    };
    let mut cmd = crate::project::child_env::command(cc);
    cmd.args(["-shared", "-nostdlib", "-Wl,--no-as-needed", "-o"])
        .arg(folder.path().join("probe.so"))
        .args(libraries)
        .args(names.iter().map(|name| format!("-Wl,-y,{name}")))
        // The lines that are read below are translated in other locales.
        .env("LC_ALL", "C");
    let Ok(out) = cmd.output() else {
        return found;
    };
    let text = [out.stdout, out.stderr].concat();
    for line in String::from_utf8_lossy(&text).lines() {
        // The GNU linkers say the first, lld says the second.
        for marker in [": definition of ", ": shared definition of "] {
            if let Some((head, name)) = line.split_once(marker) {
                let file = head.rsplit(": ").next().unwrap_or(head);
                found
                    .entry(name.trim().to_string())
                    .or_insert_with(|| file.to_string());
            }
        }
    }
    found
}
