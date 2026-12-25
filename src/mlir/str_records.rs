// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Which String literals need a record of their own on MLIR.
//!
//! memory.md, "Records and containers": each evaluation of a literal makes a
//! new record, and one read-only record may stand for all of them when no
//! change can reach it. A `ConstStr` lowers to that one read-only record. This
//! pass finds the literals that a change can reach and puts a call of the
//! runtime function [`RECORD_FN`] behind each: a new record over the same
//! bytes. It works on a copy that only the MLIR text is made from, so the
//! canonical IR, its mic@3 bytes and its trace hash do not move, and a module
//! without such a literal keeps its MLIR text.
//!
//! A value is *shared* when it is only compared, read through a load, or given
//! to a function at a place that only reads. Every other use is taken as a
//! change: the answer for an instruction or a callee that this file does not
//! know is a new record, never the read-only one.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BinOp, IRModule, Instr, ValueId, instr_bodies};
use crate::opt::ir_canonical::for_each_operand;
#[cfg(feature = "cross-module-imports")]
use crate::string_reads::STRING_READS;
use crate::string_reads::reads_string;

/// Runtime function: a new record that holds the fields of the given one.
const RECORD_FN: &str = "__mind_string_record";

/// Whether a function of another module only reads its argument `index`: every
/// module of the project that exports the name says so, and a name that only
/// the standard library exports is the runtime function. Without a module table
/// the module stands alone: every name that it does not define is the runtime
/// function, except one that it declares `extern` (`foreign`).
#[cfg(feature = "cross-module-imports")]
fn outside_reads(name: &str, index: usize, foreign: bool) -> bool {
    crate::project::active_module_table::with(|table| {
        let Some(table) = table else {
            return !foreign && reads_string(name, index);
        };
        let own = |known: &str| {
            let all = table.exported_fn_candidate_refs(known);
            all.into_iter()
                .filter(|(module, _)| !module.starts_with("std."))
                .map(|(_, function)| function.read_only_params.get(index) == Some(&true))
                .collect::<Vec<_>>()
        };
        let answers = own(name);
        if answers.is_empty() {
            return reads_string(name, index);
        }
        // The answers of a module rest on the runtime functions it calls. A
        // project that defines one of those names itself gets no answer.
        answers.iter().all(|reads| *reads)
            && STRING_READS.iter().all(|(known, _)| own(known).is_empty())
    })
}

#[cfg(not(feature = "cross-module-imports"))]
fn outside_reads(name: &str, index: usize, foreign: bool) -> bool {
    !foreign && reads_string(name, index)
}

/// A value of one function: ids are counted for each function on its own.
type Place = (usize, ValueId);

/// A value that a loop carries: its name, init and exit id.
type Carried = (String, ValueId, ValueId);

#[derive(Default)]
struct Flow {
    /// Parameters of the functions that this module defines.
    params: BTreeMap<String, Vec<Vec<Place>>>,
    /// For a value: the values it can be the same record as, seen backward.
    from: BTreeMap<Place, Vec<Place>>,
    /// Values that a change can reach.
    changed: BTreeSet<Place>,
    /// Functions seen so far. The scope of a function is its number.
    scopes: usize,
}

impl Flow {
    fn of(module: &IRModule) -> Self {
        let mut flow = Flow::default();
        flow.declare(&module.instrs);
        flow.scopes = 0;
        flow.walk(&module.instrs, 0, &[], module);
        let mut open: Vec<Place> = flow.changed.iter().copied().collect();
        while let Some(place) = open.pop() {
            for source in flow.from.get(&place).into_iter().flatten() {
                if flow.changed.insert(*source) {
                    open.push(*source);
                }
            }
        }
        flow
    }

    /// Record the parameters of every function, in the order of [`Self::walk`].
    fn declare(&mut self, instrs: &[Instr]) {
        for instr in instrs {
            if let Instr::FnDef { name, params, .. } = instr {
                self.scopes += 1;
                let places = params.iter().map(|(_, id)| (self.scopes, *id)).collect();
                self.params.entry(name.clone()).or_default().push(places);
            }
            for body in instr_bodies(instr) {
                self.declare(body);
            }
        }
    }

    fn same(&mut self, to: Place, from: Place) {
        self.from.entry(to).or_default().push(from);
    }

    fn walk(&mut self, instrs: &[Instr], scope: usize, around: &[Carried], module: &IRModule) {
        for instr in instrs {
            if let Instr::FnDef {
                params,
                ret_id,
                body,
                ..
            } = instr
            {
                self.scopes += 1;
                let inner = self.scopes;
                for part in body {
                    if let Instr::Param { dst, index, .. } = part {
                        if let Some((_, id)) = params.get(*index) {
                            self.same((inner, *dst), (inner, *id));
                        }
                    }
                }
                self.changed.extend(ret_id.map(|id| (inner, id)));
                self.walk(body, inner, &[], module);
                continue;
            }
            let carried = self.step(instr, scope, around, module);
            for body in instr_bodies(instr) {
                self.walk(body, scope, carried.as_deref().unwrap_or(around), module);
            }
        }
    }

    /// The uses that one instruction makes itself. A loop gives what it carries.
    fn step(
        &mut self,
        instr: &Instr,
        scope: usize,
        around: &[Carried],
        module: &IRModule,
    ) -> Option<Vec<Carried>> {
        match instr {
            Instr::BinOp { dst, op, lhs, rhs } => match op {
                BinOp::Add | BinOp::Sub => {
                    self.same((scope, *dst), (scope, *lhs));
                    self.same((scope, *dst), (scope, *rhs));
                }
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {}
                _ => self.changed.extend([(scope, *lhs), (scope, *rhs)]),
            },
            Instr::Call { name, args, .. } => self.call(name, args, scope, module),
            Instr::If {
                then_result,
                else_result,
                dst,
                merges,
                ..
            } => {
                for (to, a, b) in merges.iter().chain([&(*dst, *then_result, *else_result)]) {
                    self.same((scope, *to), (scope, *a));
                    self.same((scope, *to), (scope, *b));
                }
            }
            Instr::While {
                live_vars,
                init_ids,
                exit_ids,
                ..
            } => {
                let carried: Vec<Carried> = live_vars
                    .iter()
                    .zip(init_ids.iter().zip(exit_ids))
                    .map(|((name, _), (init, exit))| (name.clone(), *init, *exit))
                    .collect();
                for ((_, post), (_, init, exit)) in live_vars.iter().zip(&carried) {
                    self.same((scope, *exit), (scope, *init));
                    self.same((scope, *exit), (scope, *post));
                    self.same((scope, *init), (scope, *post));
                }
                return Some(carried);
            }
            Instr::Break { live } | Instr::Continue { live } => {
                for (name, id) in live {
                    for (_, init, exit) in around.iter().filter(|(known, ..)| known == name) {
                        self.same((scope, *init), (scope, *id));
                        self.same((scope, *exit), (scope, *id));
                    }
                }
            }
            Instr::Region { .. } => {}
            other => for_each_operand(other, |id| {
                self.changed.insert((scope, id));
            }),
        }
        None
    }

    fn call(&mut self, name: &str, args: &[ValueId], scope: usize, module: &IRModule) {
        if let Some(defined) = self.params.get(name).cloned() {
            for (index, arg) in args.iter().enumerate() {
                for params in &defined {
                    match params.get(index) {
                        Some(param) => self.same(*param, (scope, *arg)),
                        None => {
                            self.changed.insert((scope, *arg));
                        }
                    }
                }
            }
            return;
        }
        let foreign = declared_extern(module, name);
        for (index, arg) in args.iter().enumerate() {
            let loads = index == 0 && name.starts_with("__mind_load_");
            if !loads && !outside_reads(name, index, foreign) {
                self.changed.insert((scope, *arg));
            }
        }
    }
}

/// Whether the module declares `name` as an `extern` symbol. A declaration
/// stands at the top of the module.
fn declared_extern(module: &IRModule, name: &str) -> bool {
    #[cfg(feature = "std-surface")]
    return module
        .instrs
        .iter()
        .any(|i| matches!(i, Instr::ExternFnDecl { name: n, .. } if n == name));
    #[cfg(not(feature = "std-surface"))]
    {
        let _ = (module, name);
        false
    }
}

/// The module that the MLIR text is made from: `module` itself when no change
/// can reach a literal, else a copy with a new record behind each such literal.
pub(super) fn own_records(module: &IRModule) -> Cow<'_, IRModule> {
    if !holds_literal(&module.instrs) {
        return Cow::Borrowed(module);
    }
    let flow = Flow::of(module);
    let mut copy = module.clone();
    let mut scopes = 0;
    let mut next = above(&copy.instrs);
    if rewrite(&mut copy.instrs, 0, &mut scopes, &mut next, &flow.changed) {
        Cow::Owned(copy)
    } else {
        Cow::Borrowed(module)
    }
}

fn holds_literal(instrs: &[Instr]) -> bool {
    instrs.iter().any(|i| {
        matches!(i, Instr::ConstStr { .. }) || instr_bodies(i).into_iter().any(holds_literal)
    })
}

/// The first id that no instruction of `instrs` and of the functions in it uses.
fn above(instrs: &[Instr]) -> usize {
    let mut next = 0;
    for instr in instrs {
        let mut ids: Vec<ValueId> = crate::ir::instruction_dst(instr).into_iter().collect();
        for_each_operand(instr, |id| ids.push(id));
        match instr {
            Instr::FnDef { params, ret_id, .. } => {
                ids.extend(params.iter().map(|p| p.1).chain(*ret_id));
            }
            Instr::If {
                cond_id,
                then_result,
                else_result,
                dst,
                branch_bindings,
                merges,
                ..
            } => {
                ids.extend([*cond_id, *then_result, *else_result, *dst]);
                ids.extend(branch_bindings.iter().map(|b| b.1));
                ids.extend(merges.iter().map(|m| m.0));
            }
            Instr::While {
                cond_id,
                live_vars,
                exit_ids,
                ..
            } => {
                ids.push(*cond_id);
                ids.extend(
                    live_vars
                        .iter()
                        .map(|v| v.1)
                        .chain(exit_ids.iter().copied()),
                );
            }
            Instr::Region {
                result,
                enter_id,
                exit_id,
                ..
            } => ids.extend([*result, *enter_id, *exit_id]),
            _ => {}
        }
        // The largest id stands for no value.
        let above_each = ids.iter().filter_map(|id| id.0.checked_add(1));
        next = above_each.fold(next, usize::max);
        next = instr_bodies(instr)
            .into_iter()
            .fold(next, |n, b| n.max(above(b)));
    }
    next
}

/// Put the call behind each literal whose place is in `changed`.
fn rewrite(
    instrs: &mut Vec<Instr>,
    scope: usize,
    scopes: &mut usize,
    next: &mut usize,
    changed: &BTreeSet<Place>,
) -> bool {
    let mut any = false;
    let mut out = Vec::with_capacity(instrs.len());
    for mut instr in std::mem::take(instrs) {
        let mut inner = scope;
        if matches!(instr, Instr::FnDef { .. }) {
            *scopes += 1;
            inner = *scopes;
        }
        let bodies: [Option<&mut Vec<Instr>>; 3] = match &mut instr {
            Instr::FnDef { body, .. } | Instr::Region { body, .. } => [Some(body), None, None],
            Instr::While {
                cond_instrs, body, ..
            } => [Some(cond_instrs), Some(body), None],
            Instr::If {
                cond_instrs,
                then_instrs,
                else_instrs,
                ..
            } => [Some(cond_instrs), Some(then_instrs), Some(else_instrs)],
            _ => [None, None, None],
        };
        for body in bodies.into_iter().flatten() {
            any |= rewrite(body, inner, scopes, next, changed);
        }
        match instr {
            Instr::ConstStr { dst, value } if changed.contains(&(scope, dst)) => {
                let shared = ValueId(*next);
                *next += 1;
                any = true;
                out.push(Instr::ConstStr { dst: shared, value });
                out.push(Instr::legacy_call(dst, RECORD_FN, vec![shared]));
            }
            other => out.push(other),
        }
    }
    *instrs = out;
    any
}

#[cfg(test)]
#[path = "str_records_tests.rs"]
mod tests;
