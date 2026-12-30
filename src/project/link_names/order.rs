// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The functions that a written name can mean, in the order of the module docs of `calls.rs`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use super::super::{AMBIENT_STD, POSIX, ProgramFn};
use super::{Callee, FILE, Signature, Walk, Written, active, choice};
use crate::ast::{Module, Node, Span};

/// The module whose function each written call of a name means; `None` when two calls differ.
pub(super) fn owners(written: &Written) -> BTreeMap<String, Option<String>> {
    let mut meant = BTreeMap::new();
    for ((.., name), callee) in written {
        let owner = callee.signature().map(|(owner, _)| owner.clone());
        let known = meant.entry(name.clone()).or_insert_with(|| owner.clone());
        if *known != owner {
            *known = None;
        }
    }
    meant
}

/// Each written call of the open file whose name the program shares with std, with the module and
/// the name of the function that it means: `mindc test` calls the same one. A method stands aside,
/// for the runner has it under its type.
pub(crate) fn contested_calls() -> Vec<(Span, String, String)> {
    let Some(names) = active() else {
        return Vec::new();
    };
    let method = |name: &String, module: &String| {
        let mut all = names.program.get(name).into_iter().flatten();
        all.any(|f| f.module == *module && f.method)
    };
    FILE.with(|file| {
        let file = file.borrow();
        let written = file.iter().flat_map(|file| &file.written);
        let found = written.filter_map(|((start, end, name), callee)| {
            let (module, _) = callee.signature()?;
            let call = (Span::new(*start, *end), module.clone(), name.clone());
            (!method(name, module)).then_some(call)
        });
        found.collect()
    })
}

/// The module and the declared types of the function that the call of `name` at `span` means, where
/// the calls of the open file mean two functions of this name.
pub(crate) fn differing(name: &str, span: Span) -> Option<(String, Signature)> {
    FILE.with(|file| {
        let file = file.borrow();
        let file = file.as_ref()?;
        let two = matches!(file.meant.get(name), Some(None));
        let at = (span.start(), span.end(), name.to_string());
        file.written.get(&at).filter(|_| two)?.signature().cloned()
    })
}

/// The program modules whose function a written call of the source `module` means, by contested
/// name. `source` is its file: the linkage plan has no other name of the module.
pub(crate) fn program_calls(module: &Module, source: &Path) -> BTreeMap<String, BTreeSet<String>> {
    let mut found: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let Some(names) = active() else {
        return found;
    };
    let file = source.with_extension("");
    let of_file = names.modules.iter();
    let of_file = of_file.filter(|m| file.ends_with(m.split('.').collect::<std::path::PathBuf>()));
    let own = of_file.max_by_key(|m| m.len());
    let _at = own.map(|m| crate::qualified_enums::ModuleGuard::install(m.clone()));
    for ((.., name), callee) in Walk::of(&names, module).file(module).written {
        let owner = callee.signature().map(|(owner, _)| owner);
        if let Some(owner) = owner.filter(|m| names.modules.contains(*m)) {
            found.entry(name).or_default().insert(owner.clone());
        }
    }
    found
}

impl Walk<'_> {
    /// True when `name` is only a method of the program and an imported std module gives it
    /// too: a bare call then means std. (The tree here has the methods as functions already.)
    pub(super) fn method_yields(&self, name: &str) -> bool {
        let program = self.names.program.get(name);
        let std = self.names.std.get(name).into_iter().flatten();
        program.is_some_and(|all| all.iter().all(|f| f.method))
            && std.copied().any(|m| self.imported(m))
    }

    fn imported(&self, module: &str) -> bool {
        self.imports.iter().any(|i| i.module == module)
    }

    /// The function that `use m.f` names, with or without `pub`.
    fn item(&self, name: &str) -> Option<Callee> {
        let mut imports = self.imports.iter();
        let import = imports.find(|i| {
            i.item.as_deref() == Some(name) && self.names.modules.contains(i.module.as_str())
        })?;
        let own = self.member(&import.module, name);
        own.or_else(|| {
            let mut given = self.given_on(&import.path, name).into_iter();
            given.find_map(|module| self.member(&module, name))
        })
    }

    /// The functions that a bare call of `name` can mean, and the one that stands when none
    /// of them fits. A function that its file does not give out stands behind each that a
    /// file gives out and each std function that takes the call.
    pub(super) fn candidates(&self, name: &str, args: &[Node]) -> (Vec<Callee>, Option<Callee>) {
        if let Some(found) = self.item(name) {
            return (vec![found.clone()], Some(found));
        }
        let whole_imports = || self.imports.iter().filter(|i| i.item.is_none());
        let given = whole_imports().flat_map(|i| self.given_on(&i.path, name));
        let given: BTreeSet<String> = given.collect();
        let std = self.names.std.get(name).map_or(&[][..], Vec::as_slice);
        let (mut std_in, mut std_out): (Vec<&str>, Vec<&str>) =
            (std.iter().copied()).partition(|m| self.imported(m) || given.contains(*m));
        let program = self.names.program.get(name).map_or(&[][..], Vec::as_slice);
        let methods_too = std_in.is_empty();
        let public = program.iter();
        let public = public.filter(|f| f.given && (!f.method || methods_too));
        // `use m.g` brings `g` in and no other function of `m`.
        let whole = |m: &str| whole_imports().any(|i| i.module == m);
        let public = public.map(|f| f.module.as_str());
        let (mut own_in, own_out): (Vec<&str>, Vec<&str>) =
            public.partition(|m| whole(m) || given.contains(*m));
        own_in.sort_by_key(|m| !whole(m));
        // A number that the call writes, or a struct or enum, is no handle: std is none for
        // it where a function of the program takes the arguments.
        let count = args.len();
        let of_count = |f: &ProgramFn| !f.method && f.signature.0.len() == count;
        if program.iter().any(of_count) {
            let none = |m: &str| self.no_handle(m, name, args);
            std_in.retain(|m| !none(m));
            std_out.retain(|m| !none(m));
        }
        let (ambient, other): (Vec<&str>, Vec<&str>) =
            std_out.into_iter().partition(|m| AMBIENT_STD.contains(m));
        let members = |modules: &[&str]| -> Vec<Callee> {
            let found = modules.iter().filter_map(|m| self.member(m, name));
            found.collect()
        };
        // Those that no file gives out and that take the arguments, of an imported file first.
        let kept = program.iter().filter(|f| !f.given && of_count(f));
        let mut kept: Vec<&ProgramFn> = kept.collect();
        kept.sort_by_key(|f| !self.imported(&f.module));
        let kept: Vec<&str> = kept.iter().map(|f| f.module.as_str()).collect();
        let mut private = members(&kept);
        let (lead, next, last) = match own_in.is_empty() {
            // Std stands between a given function that does not take the call and one that no
            // file gives out.
            false => {
                let between = match private.is_empty() {
                    true => Vec::new(),
                    false => std_in.into_iter().chain(ambient).collect(),
                };
                (own_in, between, Vec::new())
            }
            true => {
                let other = other.into_iter().filter(|m| *m != POSIX);
                let other: Vec<&str> = other.collect();
                let lead = std_in.into_iter().chain(ambient).collect();
                (lead, own_out, other)
            }
        };
        let (mut found, mut next, mut last) = (members(&lead), members(&next), members(&last));
        if found.is_empty() && next.is_empty() && last.is_empty() {
            let runtime = self.names.runtime_symbol(name).map(|symbol| Callee {
                symbol,
                found: Some((String::new(), (Vec::<_>::new(), None) as Signature)),
            });
            // A function that no file gives out stands before a name that only the runtime
            // has; a name that std gives by the runtime goes first where it takes the call.
            let of_std = || {
                std.is_empty()
                    && self.names.hides_private(name, |_| false)
                    && choice::c_arity(name).is_none_or(|n| n == count)
            };
            if private.is_empty() || of_std() {
                found.extend(runtime);
            }
            // Neither the runtime helper nor a function of the program takes the call: it means
            // one of the program, so its count is refused there, not in the text of mlir-opt.
            let none_takes = choice::c_arity(name).is_some_and(|n| n != count);
            if none_takes && private.is_empty() && !found.is_empty() {
                let own = program.iter().filter(|f| !f.given && !f.method);
                let own: Vec<&str> = own.map(|f| f.module.as_str()).collect();
                found.extend(members(&own));
            }
        }
        // The type of an argument does not decide between a module in sight and another file.
        let takes = |c: &Callee| {
            c.signature()
                .is_none_or(|(_, (params, _))| params.len() == count)
        };
        // Of what no import shows, only a function that takes the arguments stands: the type
        // check did not see it either.
        if !found.iter().any(takes) {
            next.retain(takes);
            last.retain(takes);
            found.append(&mut next);
            // Never before a function that takes the call: an `i64` may hold a handle, so
            // the type of an argument does not decide.
            if !found.iter().any(takes) {
                found.append(&mut private);
            }
            found.append(&mut last);
        }
        let taker = found.iter().find(|c| takes(c));
        let fallback = taker.or(found.first()).cloned();
        (found, fallback)
    }
}
