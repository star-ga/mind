// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! ORACLE-NOTE: the bridge recomputes the provenance note (MIND note type 1 or 2) of each native
//! artifact and refuses a mismatch; a note that the oracle cannot recompute is a warning. The oracle is the seed-then-prune module of the
//! deleted `mind-native` backend, which `tests/_ref_mic3_dump.rs` pins with these same functions.

mod reached;
use reached::Short;

use std::collections::{BTreeSet, HashMap};

use crate::ast::{Literal, Module, Node, TypeAnn};
use crate::diagnostics::build_warnings::of_this_run;
use crate::ir::{GlobalEnums, IRModule, Instr};

/// The run of the compiler, and the hash that was computed beside it: `None` is no hash.
type Run<R> = (R, Option<[u8; 32]>);

/// Can `user`, whose text is `region`, be in the class of the programs with a trace hash
/// (`nb_note_class.mind`)? A no is sure, and a yes only costs a run of the compiler.
fn may_have_trace_hash(region: &[u8], user: &Module) -> bool {
    let number = |ty: &TypeAnn| matches!(ty, TypeAnn::ScalarI64 | TypeAnn::ScalarF64);
    let numbers = user.items.iter().all(|item| match item {
        Node::FnDef(f, _) => {
            f.ret_type.as_ref().is_some_and(number) && f.params.iter().all(|p| number(&p.ty))
        }
        _ => false,
    });
    numbers && !never_has_trace_hash(region)
}

/// The text alone keeps the program out of that class: its compiler gets the whole std.
pub(super) fn never_has_trace_hash(region: &[u8]) -> bool {
    let outside = ["\"", "[", "&&", "||", "__mind_", "true", "false", " as "];
    !std::str::from_utf8(region).is_ok_and(|t| !outside.iter().any(|o| t.contains(o)))
}

/// Run `compile` on the std texts that it needs and compute the hash of the note beside it, for a
/// program that can have one.
///
/// A trace hash covers what the program reaches. So a program that names no function of std is
/// compiled by the compiler that ships (`own`) with an empty one in the place of each first, and `note` reads what the run wrote. That
/// run counts when its note is the hash and nothing that is left calls a function that went: then
/// the whole std gives the same code and the same note. In each other case, a source note (it covers
/// the whole std) and a refusal among them, the compiler gets the whole std.
pub(super) fn beside<R>(
    std_sources: &[Vec<u8>],
    (user_region, user): (&[u8], &Module),
    own: bool,
    compile: impl Fn(&[Vec<u8>]) -> R,
    note: impl Fn(&R) -> Option<(u32, [u8; 32])>,
) -> Run<R> {
    if !may_have_trace_hash(user_region, user) {
        // The note is the hash of the source, so the trace hash waits for a compiler that writes one.
        let run = compile(std_sources);
        let wrote = note(&run).is_some_and(|(kind, _)| kind == 1);
        let short = wrote.then(|| reached::shorten(std_sources, user_region, &own_functions(user)));
        let hash = short
            .flatten()
            .and_then(|s| hashed(Some(&s), user, || ()).1);
        return (run, hash);
    }
    let short = reached::shorten(std_sources, user_region, &own_functions(user));
    let alone = short.as_ref().filter(|short| own && short.kept == 0);
    let Some(alone) = alone else {
        return hashed(short.as_ref(), user, || compile(std_sources));
    };
    let (run, hash) = hashed(short.as_ref(), user, || compile(&alone.compiled));
    let marked = super::seed::compiler_notes_level();
    let due = hash.map(|hash| (1, at_level(hash, user_region, marked)));
    match due.is_some() && note(&run) == due {
        true => (run, hash),
        false => (compile(std_sources), hash),
    }
}

/// Run `compile`, which waits for the compiler, and compute the hash of the `short` std beside it.
fn hashed<R>(short: Option<&Short>, user: &Module, compile: impl FnOnce() -> R) -> Run<R> {
    let hash = || short.and_then(|short| trace_hash(&short.hashed, user, &short.gone).ok());
    let stack = crate::parser::limits::COMPILE_STACK;
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new().stack_size(stack);
        let early = thread.spawn_scoped(scope, of_this_run(hash));
        let run = compile();
        let early = early.ok().and_then(|thread| thread.join().ok());
        (run, early.flatten())
    })
}

/// The note of a program whose hash is `hash`. A `marked` compiler binds the level into it: under
/// the line `// mind: native_opt = full` the note is the sha256 of the hash and of that line.
fn at_level(hash: [u8; 32], user_region: &[u8], marked: bool) -> [u8; 32] {
    let full = |text| crate::parser::directives::active_set(text) & 1 != 0;
    if !marked || !std::str::from_utf8(user_region).is_ok_and(full) {
        return hash;
    }
    let line = user_region.split(|b| matches!(b, b'\r' | b'\n')).next();
    crate::deps::mini_sha256(&[&hash[..], line.unwrap_or_default()].concat())
}

/// The source note of an image whose compiler got the texts `std` and the program `user_region`.
pub(super) fn source_note(std: &[Vec<u8>], user_region: &[u8]) -> [u8; 32] {
    let mut parts: Vec<&[u8]> = std.iter().flat_map(|text| [&text[..], b"\n"]).collect();
    parts.push(user_region);
    let marked = super::seed::compiler_notes_level();
    at_level(super::seed::sha256(&parts), user_region, marked)
}

/// Compare the provenance note of `elf` with its oracle. Type 1 (the trace hash) must equal the
/// Rust oracle over `std_sources` (the std texts the compiler received) and the admitted `user`
/// module. Type 2 (written when the compiler cannot compute a trace hash) must equal the sha256 of
/// `std_blob` ++ `user_region`, the source the compiler received. When `early`, the hash of
/// [`beside`], is the note, the note is right; else the whole std decides. Only a `MINDC_NATIVE_ELF`
/// substitute may write no note: the host-native transport fixtures write none. A substitute without
/// the mark of the level can be a script that starts a compiler with it, so its note may bind the level.
pub(super) fn check_trace_note(
    elf: &[u8],
    (std_sources, early): (&[Vec<u8>], Option<[u8; 32]>),
    (std_blob, user_region): (&[u8], &[u8]),
    user: &Module,
    path: &str,
) -> Result<(), String> {
    let Some((kind, note)) = super::elf_note::provenance_note_of_elf(elf) else {
        if std::env::var_os("MINDC_NATIVE_ELF").is_some() {
            eprintln!(
                "warning[backend-native]: the substitute compiler wrote no MIND provenance note; the oracle compare did not run (native.trace_note_absent)"
            );
            return Ok(());
        }
        return Err(format!(
            "`{path}`: the artifact carries no MIND provenance note. No artifact written. (native.trace_note_absent)"
        ));
    };
    let marked = super::seed::compiler_notes_level();
    let level = |hash| at_level(hash, user_region, marked);
    let is_note = |hash| note == level(hash) || note == at_level(hash, user_region, true);
    let (oracle, what) = if kind == 1 {
        if early.is_some_and(is_note) {
            return Ok(());
        }
        match oracle_trace_hash(std_sources, user) {
            Ok(hash) => (hash, "trace note"),
            Err(why) => {
                crate::diagnostics::release_notice::warn(
                    "backend-native",
                    "native.trace_note_unverifiable",
                    &format!(
                        "`{path}`: the reference cannot recompute the trace note, so nothing compared it: {why}"
                    ),
                );
                return Ok(());
            }
        }
    } else {
        (super::seed::sha256(&[std_blob, user_region]), "source note")
    };
    if !is_note(oracle) {
        let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        return Err(format!(
            "`{path}`: the artifact's {what} {} is not the oracle's {}: the compiler built another module than the admitted one. No artifact written. (native.trace_note_mismatch)",
            hex(&note),
            hex(&level(oracle))
        ));
    }
    Ok(())
}

/// sha256 of the legacy mic@3 bytes of the seeded module (std texts ahead of `user`), pruned to
/// what the user functions reach. Lowering and encoding run behind a panic boundary.
pub fn oracle_trace_hash(std_sources: &[Vec<u8>], user: &Module) -> Result<[u8; 32], String> {
    trace_hash(std_sources, user, &BTreeSet::new())
}

/// The names of the functions of `user`: each takes the place of a std function with its name.
fn own_functions(user: &Module) -> Vec<String> {
    let name = |item: &Node| match item {
        Node::FnDef(f, _) => Some(f.name.clone()),
        _ => None,
    };
    user.items.iter().filter_map(name).collect()
}

/// [`oracle_trace_hash`] of std texts without the functions `gone`: no hash when the user functions
/// reach one of them. A std function whose name the user takes leaves the value of a pruned one behind:
/// a program with a trace hash calls no std function, so none of them means it.
fn trace_hash(
    std_sources: &[Vec<u8>],
    user: &Module,
    gone: &BTreeSet<String>,
) -> Result<[u8; 32], String> {
    let roots = own_functions(user);
    let mut combined = Module::default();
    for (i, src) in std_sources.iter().enumerate() {
        let text = std::str::from_utf8(src).map_err(|e| format!("std seed {i}: {e}"))?;
        let parsed =
            crate::parser::parse(text).map_err(|_| format!("std seed {i} does not parse"))?;
        combined
            .items
            .extend(parsed.items.into_iter().map(|item| match &item {
                Node::FnDef(f, at) if roots.contains(&f.name) => Node::Lit(Literal::Int(0), *at),
                _ => item,
            }));
    }
    // The admission leaves a trait with no method out in the same way.
    let user_items = user.items.iter();
    let user_items = user_items.filter(|n| !super::admission::empty_trait(n));
    combined.items.extend(user_items.cloned());
    let previous = crate::ir::with_global_enums(GlobalEnums::clone);
    crate::ir::set_global_enums(combined_struct_registry(&combined));
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (lowered, _kept) =
            crate::eval::string_equality::segments::lower_seeded_reference(&combined);
        lowered.map(|mut ir| {
            let reached = prune_unreachable_fns(&mut ir, &roots);
            // The compiler writes an empty export table: the note covers no export set.
            ir.exports.clear();
            (reached.is_disjoint(gone)).then(|| crate::ir::ir_trace_hash(&ir))
        })
    }));
    std::panic::set_hook(hook);
    crate::ir::set_global_enums(previous);
    match run {
        Ok(Ok(Some(hash))) => Ok(hash),
        Ok(Ok(None)) => Err("the program reaches a function that was left out".to_string()),
        Ok(Err(refusal)) => Err(format!("seeded lowering refused: {refusal}")),
        Err(p) => Err(format!(
            "seeded lowering stopped: {}",
            p.downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| p.downcast_ref::<&str>().copied())
                .unwrap_or("(no message)")
        )),
    }
}

/// Bare-name struct schemas of every `StructDef`, as the project builder installs them: a std
/// function may read a field of a struct that a LATER std module declares.
pub fn combined_struct_registry(combined: &Module) -> GlobalEnums {
    let mut registry = GlobalEnums::default();
    for item in &combined.items {
        if let Node::StructDef { name, fields, .. } = item {
            let names = fields.iter().map(|f| f.name.clone()).collect();
            registry.structs.insert(
                name.clone(),
                (names, fields.iter().map(|f| f.ty.clone()).collect()),
            );
        }
    }
    registry
}

fn collect_call_names(body: &[Instr], out: &mut Vec<String>) {
    for ins in body {
        match ins {
            Instr::Call { name, .. } => out.push(name.clone()),
            Instr::If {
                cond_instrs,
                then_instrs,
                else_instrs,
                ..
            } => {
                for part in [cond_instrs, then_instrs, else_instrs] {
                    collect_call_names(part, out);
                }
            }
            Instr::While {
                cond_instrs, body, ..
            } => {
                collect_call_names(cond_instrs, out);
                collect_call_names(body, out);
            }
            _ => {}
        }
    }
}

/// Keep only the functions that `roots` reach through calls (the last body of a name wins), and
/// give back each name that is reached.
pub fn prune_unreachable_fns(ir: &mut IRModule, roots: &[String]) -> BTreeSet<String> {
    let mut reachable: BTreeSet<String> = roots.iter().cloned().collect();
    let mut bodies: HashMap<&str, &[Instr]> = HashMap::new();
    for ins in &ir.instrs {
        if let Instr::FnDef { name, body, .. } = ins {
            bodies.insert(name.as_str(), body.as_slice());
        }
    }
    let mut worklist: Vec<String> = reachable.iter().cloned().collect();
    while let Some(name) = worklist.pop() {
        let mut callees = Vec::new();
        collect_call_names(
            bodies.get(name.as_str()).copied().unwrap_or_default(),
            &mut callees,
        );
        for callee in callees {
            if reachable.insert(callee.clone()) {
                worklist.push(callee);
            }
        }
    }
    ir.instrs.retain(
        |ins| !matches!(ins, Instr::FnDef { name, .. } if !reachable.contains(name.as_str())),
    );
    reachable
}

#[cfg(test)]
mod tests;
