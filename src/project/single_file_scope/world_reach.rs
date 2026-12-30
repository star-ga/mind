// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Determinism of the project and std code that a single-file entry calls.
//!
//! `mindc <entry> --emit-evidence/--emit-obj/--emit-shared` lowers the entry
//! alone, so a call into another module is a bare callee name in its IR.
//! [`follow`] walks from function to function: it resolves each callee through the
//! imports the scope captured, else by the public names of std, lowers each module it
//! reaches with the pipeline `mindc build` uses for siblings, and puts each reached body
//! behind the entry. The label rules read that one completed module. `mindc verify`
//! uses the same walk over its own std. These lines go when `mindc` asks the classifier
//! that is written in MIND.
//!
//! A function is classified by its own body, so a world-reading function does not
//! taint a caller of the pure functions beside it. A callee that matches the exports
//! of two imported modules is followed into both and stays open. The build veto reads a
//! call into a world-reading std module (the rows of `std_qualified`) from the sibling
//! source and from the lowered body: that one also holds a method, an instance of a generic
//! function and an inlined constant, under names that the source does not have. A reached module that does
//! not lower, or an export with no body, is refused and labelled nondeterministic. An
//! unclassified `extern "C"` callee and a std body change the label and are no hard veto.
//! A name that a source of the project gives to a function reaches that function also
//! where the call means the runtime or std ([`super::linked`]): such a call is in doubt.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::OnceLock;

use crate::ast::{Module, Node};
use crate::diagnostics::build_warnings::of_this_run;
use crate::ir::origin::{LINKED, Origins, is_ours, is_shared, outside_names};
use crate::ir::reach::{called_names, collect_extern_symbols, fn_reach, held_names, rename_calls};
use crate::ir::{IRModule, Instr};
use crate::pipeline::{CompileOptions, compile_source_with_name};
use crate::project::module_table::collect_module_exports;
use crate::project::single_file_scope::linked::Linked;
use crate::project::stdlib::{STDLIB_MIND_SOURCES, bundled_module_ast, std_source, std_sources};

use super::{CapturedSource, ProjectScope};

/// A nondeterministic callee reached through a project module the entry calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SiblingReach {
    /// The callee the classifier names (`entropy_fill`, `now_ns`), or the
    /// project function itself when its body could not be classified.
    pub offender: String,
    /// The project function whose body makes the call, as `module::fn`.
    pub via: String,
}

/// The entry and every body that a call of it reaches.
#[derive(Default)]
pub struct Program {
    /// The entry, and after it each followed function as `<module>/<name>`, the calls of
    /// it renamed to match, with the `extern` declarations of its module. No name of the
    /// table of our own callees holds a `/`. Both label rules read this module as it is.
    pub module: IRModule,
    /// The origin of each function that the entry calls and does not hold.
    pub origins: Origins,
    /// The calls that were not followed to one body, with their origin; `module` calls such a
    /// function `<name>/`. The word `deterministic` needs that none is here, that `doubt` is
    /// empty and that `module` is clean.
    pub open: Origins,
    /// At emission: the code that can be another one than the body that was followed. A name
    /// that a second body can have, a std that is not the bundled one, linked C code.
    pub doubt: Origins,
    /// The first HARD nondeterministic callee behind a project function: the build veto.
    pub hard: Option<SiblingReach>,
}

/// Follow the calls of `entry` through the bodies of the project (`scope`) and of std. The
/// one function for this: emission gives the scope, `mindc verify` gives the origins that
/// the file states (`stated`) and no scope. `std` is false for a build without evidence.
pub fn follow(
    entry: &IRModule,
    scope: Option<&ProjectScope>,
    stated: Option<&Origins>,
    std: bool,
    linked: &Linked,
) -> Program {
    let home = scope.and_then(|s| s.sources.first());
    let home = home.map_or("", |s| s.module_path.as_str());
    let own_std = |m: &CapturedSource| {
        m.module_path
            .trim_start_matches("crate.")
            .starts_with("std.")
    };
    let bundled = std_sources() == STDLIB_MIND_SOURCES
        && !scope.is_some_and(|s| s.sources.iter().any(own_std));
    let mut out = Program {
        module: entry.clone(),
        ..Default::default()
    };
    let mut queue: VecDeque<(String, String)> = VecDeque::new();
    let (outside, held) = (outside_names(entry), held_names(entry));
    let mut plan = BTreeMap::new();
    for name in called_names(&entry.instrs) {
        let mut to = owners(scope, home, &name, std);
        let said = stated.and_then(|s| s.get(&name));
        if held.contains(name.as_str()) {
            continue;
        }
        // The entry holds the call of a constant that another module declares. A file that names
        // a module of the project for the function means that one.
        let own = said.is_some_and(|said| said.starts_with("project:"));
        if !own && std_row(scope, home, &name, linked) {
            out.leave_open(&name, said.map_or(home, String::as_str));
            out.hard.get_or_insert_with(|| SiblingReach {
                offender: name.clone(),
                via: home.to_string(),
            });
        }
        let runtime = said.is_none_or(|said| said == "runtime");
        if !outside.contains(&name) && to.is_empty() && runtime {
            if is_shared(&name) {
                out.origins.insert(name, "runtime".into());
            }
            continue;
        }
        to.retain(|m| stated.is_none() || said == Some(m));
        let origin = match (said, to.as_slice()) {
            (Some(said), _) => said.clone(),
            (None, [m]) if !m.starts_with("std.") => format!("project:{m}"),
            (None, [m]) if bundled => m.clone(),
            (None, [m]) => format!("other:{m}"),
            _ => "unknown".into(),
        };
        out.send(&name, &origin, to, &mut queue, &mut plan);
        out.origins.insert(name, origin);
    }
    rename_calls(&mut out.module.instrs, &plan);
    let mut changed = false;
    let _scope = scope.map(ProjectScope::install);
    let mut lowered = BTreeMap::new();
    let mut seen = BTreeSet::new();
    while let Some((owner, name)) = queue.pop_front() {
        let ours = owner.starts_with("std.");
        if owner == home || (ours && !std) || !seen.insert((owner.clone(), name.clone())) {
            continue;
        }
        let (bodies, externs, reach) = lowered.entry(owner.clone()).or_insert_with(|| {
            let ir = lower(scope, &owner).unwrap_or_default();
            let (reach, externs) = (fn_reach(&ir), collect_extern_symbols(&ir.instrs));
            let mut bodies: BTreeMap<String, Vec<Instr>> = BTreeMap::new();
            for instr in ir.instrs {
                match &instr {
                    Instr::FnDef { name, .. } => {
                        bodies.entry(name.clone()).or_default().push(instr);
                    }
                    Instr::ExternFnDecl { .. } => out.module.instrs.push(instr),
                    _ => {}
                }
            }
            (bodies, externs, reach)
        });
        if out.hard.is_none() && !ours {
            let source = scope.and_then(|s| s.sources.iter().find(|m| m.module_path == owner));
            out.hard = source
                .and_then(|m| crate::std_qualified::reached_offender(&m.source, &name))
                .or_else(|| match reach.get(&name) {
                    Some(reach) => reach.hard.clone(),
                    None => Some(name.clone()),
                })
                .map(|offender| SiblingReach {
                    offender,
                    via: format!("{owner}::{name}"),
                });
        }
        if !bodies.contains_key(&name) {
            out.leave_open(&name, &owner);
        }
        for mut def in bodies.remove(&name).unwrap_or_default() {
            let mut plan = BTreeMap::new();
            for callee in called_names(std::slice::from_ref(&def)) {
                if !ours
                    && !reach.contains_key(&callee)
                    && !externs.contains(&callee)
                    && std_row(scope, &owner, &callee, linked)
                {
                    out.leave_open(&callee, &owner);
                    out.hard.get_or_insert_with(|| SiblingReach {
                        offender: callee.clone(),
                        via: format!("{owner}::{name}"),
                    });
                }
                let to = match reach.contains_key(&callee) {
                    true => vec![owner.clone()],
                    false => owners(scope, &owner, &callee, std),
                };
                let own = to.iter().any(|m| !m.starts_with("std."));
                let replaced = stated.is_none() && !bundled && !own && !to.is_empty();
                if replaced || taken(&callee, own, linked) {
                    changed |= ours;
                    out.doubt.insert(callee.clone(), owner.clone());
                }
                if to == [home] {
                    continue; // the entry holds it under this name
                }
                let known = is_ours(&callee) || externs.contains(&callee);
                if !to.is_empty() || !known {
                    out.send(&callee, &owner, to, &mut queue, &mut plan);
                }
            }
            rename_calls(std::slice::from_mut(&mut def), &plan);
            if let Instr::FnDef { name: n, .. } = &mut def {
                *n = format!("{owner}/{name}");
            }
            out.module.instrs.push(def);
        }
    }
    for (name, origin) in &mut out.origins {
        let std = origin.starts_with("std.");
        match linked.functions.get(name) {
            Some(module) if std || origin == "runtime" => *origin = format!("project:{module}"),
            // A std body that reaches a name of the project is not the bundled std any more.
            _ if std && changed => origin.insert_str(0, "other:"),
            _ if origin.starts_with("other:") => {}
            _ if origin.starts_with("project:") && taken(name, true, linked) => {}
            _ => continue,
        }
        out.doubt.insert(name.clone(), origin.clone());
    }
    if linked.native > 0 {
        let files = format!("linked:{}", linked.native);
        out.origins.insert(LINKED.into(), files.clone());
        out.doubt.insert(LINKED.into(), files);
    }
    if let Some(files) = stated.and_then(|s| s.get(LINKED)) {
        out.leave_open(LINKED, files);
    }
    out
}

impl Program {
    /// Send a call of `name` to the bodies that it can reach. One body gives the call its
    /// new name; with none or several it stays open.
    fn send(
        &mut self,
        name: &str,
        origin: &str,
        to: Vec<String>,
        queue: &mut VecDeque<(String, String)>,
        plan: &mut BTreeMap<String, String>,
    ) {
        let tail = name.rsplit(['.', ':']).next().unwrap_or(name);
        match to.as_slice() {
            [module] => drop(plan.insert(name.into(), format!("{module}/{tail}"))),
            _ => {
                // It is no row of the tables, whatever its name is; a builtin keeps its name.
                if !crate::intrinsics::callee_is_nondeterministic(name) {
                    plan.insert(name.into(), format!("{name}/"));
                }
                self.leave_open(name, origin);
            }
        }
        queue.extend(to.into_iter().map(|module| (module, tail.to_string())));
    }

    fn leave_open(&mut self, name: &str, origin: &str) {
        let open = self.open.entry(name.into());
        open.or_insert_with(|| origin.into());
    }
}

/// Whether a lowered call of `callee` in `owner` is one of a world-reading std function
/// (`std_qualified`). A function of a linked source with that name takes its place.
fn std_row(scope: Option<&ProjectScope>, owner: &str, callee: &str, linked: &Linked) -> bool {
    let tail = callee.rsplit(['.', ':']).next().unwrap_or(callee);
    !linked.functions.contains_key(tail)
        && owners(scope, owner, callee, true)
            .iter()
            .any(|module| crate::std_qualified::is_row(module, tail))
}

/// Whether a call of `name` can reach another body than the one it was followed to. A body of
/// the runtime or of std gives way to a function of any linked source with its name. A project
/// function (`own`) with a name that lowering makes itself can not be told from that one.
fn taken(name: &str, own: bool, linked: &Linked) -> bool {
    let tail = name.rsplit(['.', ':']).next().unwrap_or(name);
    match own {
        true => is_shared(tail) && !crate::intrinsics::callee_is_nondeterministic(tail),
        false => linked.functions.contains_key(tail),
    }
}

/// The modules whose public function a call of `callee` in `owner` can reach: those that
/// `owner` imports, else the std module with that name (std names are unique, a test holds
/// it) when `std` is followed and it is no name of our own.
fn owners(scope: Option<&ProjectScope>, owner: &str, callee: &str, std: bool) -> Vec<String> {
    static STD: OnceLock<BTreeMap<String, &'static str>> = OnceLock::new();
    let table = || {
        let modules = STDLIB_MIND_SOURCES.iter().map(|(m, _)| *m);
        let exports = |m| Some((m, collect_module_exports(m, bundled_module_ast(m)?)));
        let names = modules.filter_map(exports);
        let names = names.flat_map(|(m, e)| e.exported_fns.into_iter().map(move |f| (f.name, m)));
        names.collect()
    };
    let mut found: Vec<String> = scope.map_or(Vec::new(), |s| imported_targets(s, owner, callee));
    if std && found.is_empty() && !is_ours(callee) {
        found.extend(STD.get_or_init(table).get(callee).map(|m| m.to_string()));
    }
    found
}

/// The lowered names of the trait methods `module` implements: `{lowercase(Type)}_{method}`.
pub(super) fn lowered_methods(module: &Module) -> impl Iterator<Item = String> + '_ {
    module.items.iter().flat_map(|item| match item {
        Node::ImplBlock {
            type_name, methods, ..
        } => methods
            .iter()
            .filter_map(|method| match method {
                Node::FnDef(fd, _) => Some(format!("{}_{}", type_name.to_lowercase(), fd.name)),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    })
}

/// A function the entry defines under the lowered name of a method or an exported
/// function of a linked module that the entry calls. The lowered body then holds the
/// entry's own function at that call and no trace of the other one, so no evidence
/// can be written for it.
pub fn untraced_call(scope: &ProjectScope) -> Option<String> {
    let (entry, rest) = scope.sources.split_first()?;
    let called = crate::import_collision_gate::imported_fn_references(&entry.module);
    let mut own: BTreeSet<String> = lowered_methods(&entry.module).collect();
    let mut methods = BTreeSet::new();
    for item in &entry.module.items {
        crate::type_checker::nerve_walk::walk(item, &mut |node| match node {
            Node::FnDef(fd, _) => drop(own.insert(fd.name.clone())),
            Node::MethodCall { method, .. } => drop(methods.insert(format!("_{method}"))),
            _ => {}
        });
    }
    own.retain(|name| called.contains(name) || methods.iter().any(|m| name.ends_with(m)));
    rest.iter()
        .filter(|source| scope.linked.contains(&source.module_path))
        .find_map(|source| {
            let exports = scope
                .tables
                .table
                .get(&source.module_path)?
                .exported
                .iter()
                .cloned();
            exports
                .chain(lowered_methods(&source.module))
                .find(|name| own.contains(name))
        })
}

/// Every project module `owner` imports that exports a function named by `callee`'s last
/// segment. A callee no import exports (a local, std, intrinsic or builtin call) has none.
fn imported_targets(scope: &ProjectScope, owner: &str, callee: &str) -> Vec<String> {
    let name = callee.rsplit(['.', ':']).next().unwrap_or(callee);
    let exports = |m: &str| {
        let module = scope.tables.table.get(m);
        module.is_some_and(|module| module.exported_fns.iter().any(|f| f.name == name))
    };
    let targets: BTreeSet<&String> = scope
        .resolved_imports
        .iter()
        .filter(|((importer, _), target)| importer == owner && exports(target))
        .map(|(_, target)| target)
        .collect();
    targets.into_iter().cloned().collect()
}

/// The lowered body of module `owner`: a project module from the captured source, as
/// `mindc build` lowers a sibling, or a std module; `None` when it does not lower.
fn lower(scope: Option<&ProjectScope>, owner: &str) -> Option<IRModule> {
    let compile = |source: &str, name: &str| {
        let products = compile_source_with_name(source, Some(name), &CompileOptions::default());
        products.ok().map(|products| products.ir)
    };
    let sources = scope.map_or(&[][..], |s| &s.sources);
    if let Some(source) = sources.iter().find(|s| s.module_path == owner) {
        let _module = crate::qualified_enums::ModuleGuard::install(owner);
        return compile(&source.source, &source.path.to_string_lossy());
    }
    let source = std_source(owner)?;
    // A thread of its own, so that no project table of this thread reaches the std text.
    std::thread::scope(|threads| {
        std::thread::Builder::new()
            .stack_size(crate::parser::limits::COMPILE_STACK)
            .spawn_scoped(threads, of_this_run(|| compile(source, owner)))
            .ok()?
            .join()
            .ok()?
    })
}
