// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! IR admission walk for the candidate lane profile: the single lowering of
//! an admitted source, typed under the same call-resolution chain.

use super::admit::source_facts;
use super::operators::binary;
use super::records::NO_RECORDS;
use super::signature::extern_gate;
use super::types::{
    Callees, Check, Functions, LaneProfileRejection, Ty, Values, call_type_ir, conversion_type,
    equal, print_helper_type, reject, unify, value, word,
};
use super::{arrays, lists, names};
use crate::ast;
use crate::ir::{IRModule, Instr, ValueId};
use crate::types::DType;
use std::collections::{BTreeMap, BTreeSet};

/// The types of the values in scope, with the way back to an earlier state. A branch and a loop see
/// what stands in front of them: with a copy for each, a long function takes the square of its length.
#[derive(Default)]
struct Scope {
    types: Values,
    /// Each write, with what stood there.
    undo: Vec<(ValueId, Option<Ty>)>,
    /// The control of the tests: a copy of all types at each mark.
    #[cfg(test)]
    copies: Option<Vec<Values>>,
}

impl Scope {
    fn insert(&mut self, id: ValueId, ty: Ty) -> Option<Ty> {
        let old = self.types.insert(id, ty);
        self.undo.push((id, old));
        old
    }

    /// The state of now, for [`Self::leave`].
    fn mark(&mut self) -> usize {
        #[cfg(test)]
        if let Some(copies) = &mut self.copies {
            copies.push(self.types.clone());
            return copies.len() - 1;
        }
        self.undo.len()
    }

    /// Go back to the state of `mark`, and give what was written since.
    fn leave(&mut self, mark: usize) -> Values {
        #[cfg(test)]
        if let Some(copies) = &mut self.copies {
            copies.truncate(mark + 1);
            return std::mem::replace(&mut self.types, copies[mark].clone());
        }
        let mut written = Values::new();
        for (id, old) in self.undo.drain(mark..).rev() {
            let last = match old {
                Some(ty) => self.types.insert(id, ty),
                None => self.types.remove(&id),
            };
            if let Some(ty) = last {
                written.entry(id).or_insert(ty);
            }
        }
        written
    }

    /// The type of `id` at the end of a part that began here and wrote `part`.
    fn behind(&self, part: &Values, id: &ValueId) -> Option<Ty> {
        part.get(id).or_else(|| self.types.get(id)).copied()
    }
}

const UNTYPED: LaneProfileRejection = LaneProfileRejection::new("lane.ir.untyped_value");

fn get(env: &Scope, id: &ValueId) -> Check<Ty> {
    env.types.get(id).copied().ok_or(UNTYPED)
}
fn put(env: &mut Scope, id: ValueId, ty: Ty) -> Check<()> {
    let ty = match ty {
        Ty::Bool => Ty::I64,
        _ => word(ty),
    };
    if let Some(old) = env.insert(id, ty) {
        equal(ty, old)?;
    }
    Ok(())
}

/// The trap of an `assert`: its message or 0, and the two ends of its place.
fn assert_trap(name: &str, args: &[Ty]) -> Option<Ty> {
    (name == "__mind_assert_fail" && args == [Ty::I64; 3]).then_some(Ty::I64)
}

struct Ir<'a> {
    callees: Callees<'a>,
    result: Ty,
    loops: Vec<BTreeMap<String, Ty>>,
    params: &'a [(String, ValueId)],
    /// The constant arrays of this function: read only by `ArrayLoad`, never
    /// typed in the value env, so any other use is an untyped value.
    arrays: arrays::Arrays,
}
impl Ir<'_> {
    fn walk(&mut self, body: &[Instr], env: &mut Scope) -> Check<()> {
        for instr in body {
            match instr {
                Instr::ConstI64(id, _) => put(env, *id, Ty::I64)?,
                Instr::ConstF64(id, _) => put(env, *id, Ty::F64)?,
                // STRLIT-RODATA: the literal handle is an i64 address, as the old
                // `__mind_alloc` result was.
                Instr::ConstStr { dst, .. } => put(env, *dst, Ty::I64)?,
                Instr::ConstArray { dst, .. } => {
                    self.arrays.insert(*dst, Ty::I64);
                }
                Instr::ConstDenseTensor { dst, dtype, .. } if *dtype == DType::F64 => {
                    self.arrays.insert(*dst, Ty::F64);
                }
                Instr::ArrayLoad { dst, base, index } => {
                    let Some(element) = self.arrays.get(base).copied() else {
                        return reject("lane.ir.array_base");
                    };
                    equal(get(env, index)?, Ty::I64)?;
                    put(env, *dst, element)?;
                }
                Instr::Param { dst, name, index } => {
                    if self.params.get(*index) != Some(&(name.clone(), *dst)) {
                        return reject("lane.ir.parameter_binding");
                    }
                    get(env, dst)?;
                }
                Instr::BinOp { dst, op, lhs, rhs } => {
                    let ty = binary(op, get(env, lhs)?, get(env, rhs)?)?;
                    put(env, *dst, ty)?;
                }
                Instr::Call {
                    dst, name, args, ..
                } => {
                    let args = args
                        .iter()
                        .map(|a| get(env, a))
                        .collect::<Check<Vec<_>>>()?;
                    let ty = match conversion_type(name, &args)
                        .or_else(|| print_helper_type(name, &args, &self.callees))
                        .or_else(|| lists::ir_type(name, &args, &self.callees))
                        .or_else(|| self.callees.records.ir_type(name, &args))
                        .or_else(|| assert_trap(name, &args))
                    {
                        Some(ty) => ty,
                        None => call_type_ir(name, &args, self.callees)?,
                    };
                    put(env, *dst, value(ty))?;
                }
                Instr::Return { value } => equal(
                    value
                        .as_ref()
                        .map(|v| get(env, v))
                        .transpose()?
                        .unwrap_or(Ty::Unit),
                    self.result,
                )?,
                // The declaration of a constant array gives no value.
                Instr::Output(id) if self.arrays.contains_key(id) => {}
                Instr::Output(id) => {
                    equal(get(env, id)?, Ty::I64)?;
                }
                Instr::If {
                    cond_id,
                    cond_instrs,
                    then_instrs,
                    then_result,
                    else_instrs,
                    else_result,
                    dst,
                    branch_bindings,
                    merges,
                } => {
                    let start = env.mark();
                    self.walk(cond_instrs, env)?;
                    equal(get(env, cond_id)?, Ty::I64)?;
                    let branch = env.mark();
                    self.walk(then_instrs, env)?;
                    let a = env.leave(branch);
                    self.walk(else_instrs, env)?;
                    let b = env.leave(branch);
                    // A branch that surely leaves (return/break/continue)
                    // never reaches the merge, so its side is not typed there:
                    // lowering forwards the other branch's value in its place
                    // (`if c { x = 1; } else { return 0; }`).
                    let then_live = !diverges(then_instrs);
                    let else_live = !diverges(else_instrs);
                    // When BOTH leave, the merge is unreachable: every use of its
                    // ids is dead code (after this `if`, or on an enclosing
                    // branch that `diverges` therefore also marks as leaving).
                    let then_type = |id: &ValueId| env.behind(&a, id);
                    let else_type = |id: &ValueId| env.behind(&b, id);
                    let merged = |left: &ValueId, right: &ValueId| -> Check<Ty> {
                        let (left, right) = (then_type(left), else_type(right));
                        match (then_live, else_live) {
                            (true, true) => unify(left.ok_or(UNTYPED)?, right.ok_or(UNTYPED)?),
                            (true, false) => left.ok_or(UNTYPED),
                            (false, true) => right.ok_or(UNTYPED),
                            (false, false) => Ok(Ty::Never),
                        }
                    };
                    // No value in one branch, or writes of two types: the `if` has no value.
                    let value = match (then_type(then_result), else_type(else_result)) {
                        (Some(Ty::Unit), _) | (_, Some(Ty::Unit)) => Ty::Unit,
                        (Some(x), Some(y)) if then_live && else_live => {
                            unify(x, y).unwrap_or(Ty::Unit)
                        }
                        _ => merged(then_result, else_result)?,
                    };
                    let merges = merges.iter().map(|(id, l, r)| (*id, merged(l, r)));
                    let merges: Vec<_> = merges.collect();
                    let bindings = branch_bindings.iter().map(|(_, id)| (*id, merged(id, id)));
                    let bindings: Vec<_> = bindings.collect();
                    env.leave(start);
                    put(env, *dst, value)?;
                    for (id, ty) in merges {
                        put(env, id, ty?)?;
                    }
                    for (id, ty) in bindings {
                        // A binding escaping a branch must be defined on both
                        // reaching paths or be an explicit validated merge/dst.
                        if !env.types.contains_key(&id) {
                            put(env, id, ty?)?;
                        }
                    }
                }
                Instr::While {
                    cond_id,
                    cond_instrs,
                    body,
                    live_vars,
                    init_ids,
                    exit_ids,
                } => {
                    if live_vars.len() != init_ids.len() || live_vars.len() != exit_ids.len() {
                        return reject("lane.ir.loop_arity");
                    }
                    let start = env.mark();
                    let mut carried = BTreeMap::new();
                    let inits: Vec<_> = init_ids.iter().map(|init| get(env, init)).collect();
                    for ((name, post), ty) in live_vars.iter().zip(inits) {
                        let ty = ty?;
                        put(env, *post, ty)?;
                        if carried.insert(name.clone(), ty).is_some() {
                            return reject("lane.ir.loop_binding");
                        }
                    }
                    self.loops.push(carried);
                    self.walk(cond_instrs, env)?;
                    equal(get(env, cond_id)?, Ty::I64)?;
                    self.walk(body, env)?;
                    self.loops.pop();
                    let inside = env.leave(start);
                    for (((_, post), init), exit) in live_vars.iter().zip(init_ids).zip(exit_ids) {
                        let ty = get(env, init)?;
                        equal(env.behind(&inside, post).ok_or(UNTYPED)?, ty)?;
                        put(env, *exit, ty)?;
                    }
                }
                Instr::Break { live } | Instr::Continue { live } => {
                    let expected = self
                        .loops
                        .last()
                        .ok_or(LaneProfileRejection::new("lane.ir.loop_exit_scope"))?;
                    let mut seen = BTreeSet::new();
                    for (name, id) in live {
                        if !seen.insert(name) {
                            return reject("lane.ir.loop_binding");
                        }
                        let ty = get(env, id)?;
                        if let Some(want) = expected.get(name) {
                            equal(ty, *want)?;
                        }
                    }
                    if expected.keys().any(|name| !seen.contains(name)) {
                        return reject("lane.ir.loop_binding");
                    }
                }
                Instr::FnDef { .. } => return reject("lane.ir.nested_function"),
                Instr::ExternFnDecl { name, .. } => {
                    if !self.callees.externs.contains_key(name) {
                        return reject("lane.extern.unknown_symbol");
                    }
                }
                Instr::ArrayStore { .. }
                | Instr::ConstTensor(..)
                | Instr::ConstDenseTensor { .. }
                | Instr::Sum { .. }
                | Instr::Mean { .. }
                | Instr::Relu { .. }
                | Instr::ReluGrad { .. }
                | Instr::Reshape { .. }
                | Instr::ExpandDims { .. }
                | Instr::Squeeze { .. }
                | Instr::Transpose { .. }
                | Instr::Dot { .. }
                | Instr::MatMul { .. }
                | Instr::Conv2d { .. }
                | Instr::Conv2dGradInput { .. }
                | Instr::Conv2dGradFilter { .. }
                | Instr::Index { .. }
                | Instr::Slice { .. }
                | Instr::Gather { .. }
                | Instr::SparseAttr { .. }
                | Instr::Region { .. }
                | Instr::VecLoad { .. }
                | Instr::VecFma { .. }
                | Instr::VecReduceAdd { .. }
                | Instr::VecStore { .. }
                | Instr::VecLoadI32 { .. }
                | Instr::VecMulAddQ16 { .. }
                | Instr::VecReduceAddI64 { .. } => {
                    return Err(LaneProfileRejection::new(names::instr(instr)));
                }
            }
        }
        Ok(())
    }
}

/// True only when control surely leaves `instrs` before falling through: a
/// top-level `return`, `break` or `continue`, or an `if` both of whose branches
/// surely leave. Anything else (a loop, a call) may fall through.
pub(super) fn diverges(instrs: &[Instr]) -> bool {
    instrs.iter().any(|i| match i {
        Instr::Return { .. } | Instr::Break { .. } | Instr::Continue { .. } => true,
        Instr::If {
            then_instrs,
            else_instrs,
            ..
        } => diverges(then_instrs) && diverges(else_instrs),
        _ => false,
    })
}

/// Require the source and its single lowering together. The caller owns their
/// provenance/binding and the exact compiler-capability selection; this function
/// is not a validator for arbitrary independent source/IR pairs or proof data.
pub fn profile_lane_admits(source: &ast::Module, ir: &IRModule, extern_fixed: bool) -> Check<()> {
    extern_gate(source, extern_fixed)?;
    let no_seed = Functions::new();
    let facts = source_facts(source, &no_seed, false, &NO_RECORDS)?;
    check_ir(ir, &facts.user, facts.callees(&no_seed))
}

/// The IR leg for one lowering: every `FnDef` binds exactly one of
/// `functions` and is walked under `callees`.
pub(super) fn check_ir(ir: &IRModule, functions: &Functions, callees: Callees) -> Check<()> {
    let said = check_in(ir, functions, callees, Scope::default);
    // Each test of the crate that comes here asks the walk with copies too.
    #[cfg(test)]
    assert_eq!(said, check_in(ir, functions, callees, tests::of_copies));
    said
}

fn check_in(
    ir: &IRModule,
    functions: &Functions,
    callees: Callees,
    scope: fn() -> Scope,
) -> Check<()> {
    if !ir.value_types.is_empty() {
        return reject("lane.ir.aggregate_metadata");
    }
    crate::ir::check_ssa_well_formed(ir).map_err(|_| LaneProfileRejection::new("lane.ir.ssa"))?;
    let mut seen = BTreeSet::new();
    let mut globals = scope();
    let mut tables = arrays::Arrays::new();
    for instr in &ir.instrs {
        if let Instr::FnDef {
            name,
            params,
            ret_id,
            body,
            reap_threshold,
            value_types,
            semantic_types,
        } = instr
        {
            (|| -> Check<()> {
                let sig = functions
                    .get(name)
                    .ok_or(LaneProfileRejection::new("lane.ir.function_binding"))?;
                if !seen.insert(name.clone())
                    || params.len() != sig.params.len()
                    || reap_threshold.is_some()
                {
                    return reject("lane.ir.function_binding");
                }
                // Nobody reads the value of a function with no result, so the word that its last
                // statement leaves is right. For an entry the lowering writes the 0 of its end
                // (`block_value::result`), and the source walk refuses a value there.
                let result = match sig.result {
                    Ty::Unit => Ty::Never,
                    ty => word(ty),
                };
                let mut env = scope();
                for ((_, id), ty) in params.iter().zip(&sig.params) {
                    put(&mut env, *id, word(*ty))?;
                }
                let mut walk = Ir {
                    callees,
                    result,
                    loops: vec![],
                    params,
                    arrays: arrays::Arrays::new(),
                };
                walk.walk(body, &mut env)?;
                arrays::metadata(&walk.arrays, value_types)?;
                if let Some(ret) = ret_id {
                    equal(get(&env, ret)?, result)?;
                }
                if let Some(meta) = semantic_types {
                    for (id, ty) in meta.values() {
                        use crate::types::{ScalarType, SemanticType};
                        let expected = match ty {
                            SemanticType::Scalar(ScalarType::I64 | ScalarType::Bool) => Ty::I64,
                            SemanticType::Scalar(ScalarType::F64) => Ty::F64,
                            _ if arrays::semantic(&walk.arrays, id, ty) => continue,
                            _ => return reject("lane.ir.semantic_type"),
                        };
                        equal(get(&env, id)?, expected)?;
                    }
                }
                Ok(())
            })()
            .map_err(|r| r.in_function(name))?;
        } else {
            let mut top = Ir {
                callees,
                result: Ty::Unit,
                loops: vec![],
                params: &[],
                arrays: std::mem::take(&mut tables),
            };
            top.walk(std::slice::from_ref(instr), &mut globals)?;
            tables = top.arrays;
        }
    }
    if seen.len() != functions.len() {
        return reject("lane.ir.function_binding");
    }
    Ok(())
}

#[cfg(test)]
#[path = "walk_tests.rs"]
mod tests;
