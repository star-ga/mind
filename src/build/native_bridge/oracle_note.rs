// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! ORACLE-NOTE: the bridge recomputes the provenance note (MIND note type 1 or 2) of each native
//! artifact and refuses a mismatch; a note that the oracle cannot recompute is a warning. The oracle is the seed-then-prune module of the
//! deleted `mind-native` backend, which `tests/_ref_mic3_dump.rs` pins with these same functions.

mod reached;

use std::collections::{BTreeSet, HashMap};

use crate::ast::{Module, Node};
use crate::ir::{GlobalEnums, IRModule, Instr};

/// Run `compile`, which waits for the compiler, and compute the hash of the short std beside it: the
/// functions of std that the program can not reach are pruned in any case. `None`: no hash.
pub(super) fn beside<R>(
    std_sources: &[Vec<u8>],
    user_region: &[u8],
    user: &Module,
    compile: impl FnOnce() -> R,
) -> (R, Option<[u8; 32]>) {
    let hash = || {
        let short = reached::shorten(std_sources, user_region)?;
        oracle_trace_hash(&short, user).ok()
    };
    let stack = crate::parser::limits::COMPILE_STACK;
    std::thread::scope(|scope| {
        let thread = std::thread::Builder::new().stack_size(stack);
        let early = thread.spawn_scoped(scope, hash);
        let run = compile();
        let early = early.ok().and_then(|thread| thread.join().ok());
        (run, early.flatten())
    })
}

/// Compare the provenance note of `elf` with its oracle. Type 1 (the trace hash) must equal the
/// Rust oracle over `std_sources` (the std texts the compiler received) and the admitted `user`
/// module. Type 2 (written when the compiler cannot compute a trace hash) must equal the sha256 of
/// `std_blob` ++ `user_region`, the source the compiler received. When `early`, the hash of
/// [`beside`], is the note, the note is right; else the whole std decides. Only a `MINDC_NATIVE_ELF`
/// substitute may write no note: the host-native transport fixtures write none.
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
    let (oracle, what) = if kind == 1 {
        if early == Some(note) {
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
        let source = [std_blob, user_region].concat();
        (crate::deps::mini_sha256(&source), "source note")
    };
    if note != oracle {
        let hex = |d: &[u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        return Err(format!(
            "`{path}`: the artifact's {what} {} is not the oracle's {}: the compiler built another module than the admitted one. No artifact written. (native.trace_note_mismatch)",
            hex(&note),
            hex(&oracle)
        ));
    }
    Ok(())
}

/// sha256 of the legacy mic@3 bytes of the seeded module (std texts ahead of `user`), pruned to
/// what the user functions reach. Lowering and encoding run behind a panic boundary.
pub fn oracle_trace_hash(std_sources: &[Vec<u8>], user: &Module) -> Result<[u8; 32], String> {
    let mut combined = Module::default();
    for (i, src) in std_sources.iter().enumerate() {
        let text = std::str::from_utf8(src).map_err(|e| format!("std seed {i}: {e}"))?;
        let parsed =
            crate::parser::parse(text).map_err(|_| format!("std seed {i} does not parse"))?;
        combined.items.extend(parsed.items);
    }
    // The admission leaves a trait with no method out in the same way.
    let user_items = user.items.iter();
    let user_items = user_items.filter(|n| !super::admission::empty_trait(n));
    combined.items.extend(user_items.cloned());
    let roots: Vec<String> = user
        .items
        .iter()
        .filter_map(|item| match item {
            Node::FnDef(fd, _) => Some(fd.name.clone()),
            _ => None,
        })
        .collect();
    let previous = crate::ir::with_global_enums(GlobalEnums::clone);
    crate::ir::set_global_enums(combined_struct_registry(&combined));
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (lowered, _kept) =
            crate::eval::string_equality::segments::lower_seeded_reference(&combined);
        lowered.map(|mut ir| {
            prune_unreachable_fns(&mut ir, &roots);
            // The compiler writes an empty export table: the note covers no export set.
            ir.exports.clear();
            crate::ir::ir_trace_hash(&ir)
        })
    }));
    std::panic::set_hook(hook);
    crate::ir::set_global_enums(previous);
    match run {
        Ok(Ok(hash)) => Ok(hash),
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

/// Keep only the functions that `roots` reach through calls (the last body of a name wins).
pub fn prune_unreachable_fns(ir: &mut IRModule, roots: &[String]) {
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
}

#[cfg(test)]
mod tests;
