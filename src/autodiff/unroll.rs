// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! A counted loop on the path from an input to the output becomes one copy of its
//! body for each iteration, in a copy of the module. A loop is counted when its
//! condition is `counter < literal` and each iteration adds 1 to the counter.
//
// Rust today; the MIND replacement is a step of its own in the MIND autodiff pass.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{BinOp, IRModule, Instr, ValueId, instr_bodies, instruction_dst};
use crate::opt::ir_canonical::for_each_read;
use crate::opt::native_opt::for_each_operand_mut;

use super::error::AutodiffError;
use super::shapes;
use super::unroll_reason::{self as reason, refuse};

/// The most instructions that the copies of the loop bodies may have together.
const LIMIT: i64 = 65_536;

/// A `break` (`true`) or a `continue` that a copy reached, with the values it names.
type Jump<'a> = Option<(bool, &'a [(String, ValueId)])>;

#[derive(Default)]
struct Unroll {
    out: IRModule,
    /// The new value of each value that a copy defines.
    env: BTreeMap<ValueId, ValueId>,
    /// The numbers known at compile time, each with two marks: a loop copy made it, and
    /// it is a literal as written, so that it can be a bound or a start.
    known: BTreeMap<ValueId, (i64, bool, bool)>,
    /// The number of loops around the instruction that is copied.
    depth: usize,
    used: i64,
}

/// `module` with each loop that `output` reads unrolled, or `module` itself.
pub(super) fn counted(
    module: &IRModule,
    output: ValueId,
) -> Result<Cow<'_, IRModule>, AutodiffError> {
    let mut path = BTreeSet::from([output]);
    let mut loops = BTreeSet::new();
    for (at, instr) in module.instrs.iter().enumerate().rev() {
        match instr {
            Instr::While { exit_ids, .. } if exit_ids.iter().any(|id| path.contains(id)) => {
                loops.insert(at);
                for_each_read(instr, &mut |id| _ = path.insert(id));
            }
            _ if instruction_dst(instr).is_some_and(|id| path.contains(&id)) => {
                path.extend(shapes::differentiable_operands(instr));
            }
            _ => {}
        }
    }
    if loops.is_empty() {
        return Ok(Cow::Borrowed(module));
    }
    let mut unroll = Unroll::default();
    unroll.out.next_id = module.next_id;
    for (at, instr) in module.instrs.iter().enumerate() {
        if loops.contains(&at) {
            unroll.unroll(instr)?;
        } else {
            let mut same = instr.clone();
            unroll.note(&mut same);
            unroll.out.instrs.push(same);
        }
    }
    Ok(Cow::Owned(unroll.out))
}

impl Unroll {
    /// Append the copies of the body of a counted loop, one for each iteration.
    fn unroll(&mut self, instr: &Instr) -> Result<(), AutodiffError> {
        let Instr::While {
            cond_id,
            cond_instrs,
            body,
            live_vars,
            init_ids,
            exit_ids,
        } = instr
        else {
            return Err(refuse(reason::NO_COUNTER));
        };
        if let Some(why) = reason::of_body(body) {
            return Err(refuse(why));
        }
        // The limit is that of a loop that stands in no other, with those inside it.
        if self.depth == 0 {
            self.used = 0;
        }
        // `counter < bound`: nothing that the bound is made of changes in the loop.
        let Some((Instr::BinOp { dst, op, lhs, rhs }, literals)) = cond_instrs.split_last() else {
            return Err(refuse(reason::NO_COUNTER));
        };
        if *op != BinOp::Lt || dst != cond_id {
            return Err(refuse(reason::NO_COUNTER));
        }
        if init_ids.contains(rhs) {
            return Err(refuse(reason::NO_BOUND));
        }
        // What stops a condition is no part of the body, but the limit counts it.
        self.run(literals).map_err(|why| match self.used > LIMIT {
            true => why,
            false => refuse(reason::NO_BOUND),
        })?;
        let found = init_ids.iter().position(|id| id == lhs);
        let counter = found.ok_or_else(|| refuse(reason::NO_COUNTER))?;
        let mut fixed = true;
        for part in literals {
            for_each_read(part, &mut |id| fixed &= !init_ids.contains(&id));
        }
        if !fixed {
            return Err(refuse(reason::NO_BOUND));
        }
        let bound = *rhs;
        // Two variables that start as one value which the body reads are one name too many.
        let mut read = BTreeSet::new();
        for part in body {
            for_each_read(part, &mut |id| _ = read.insert(id));
        }
        let mut seen = BTreeSet::new();
        if init_ids
            .iter()
            .any(|id| !seen.insert(id) && read.contains(id))
        {
            return Err(refuse(reason::TWO_NAMES));
        }
        let literal = |id| self.known.get(&self.at(id)).filter(|known| known.2);
        let (Some(&(start, ..)), Some(&(end, ..))) = (literal(init_ids[counter]), literal(bound))
        else {
            return Err(refuse(reason::NO_BOUND));
        };
        let count = if end <= start {
            0
        } else {
            let count = end.checked_sub(start).filter(|n| *n <= LIMIT);
            count.ok_or_else(|| refuse(reason::TOO_MANY))?
        };
        let mut current: Vec<ValueId> = init_ids.iter().map(|id| self.at(*id)).collect();
        let before = self.env.clone();
        self.depth += 1;
        for step in 1..=count {
            // A counter is no literal for a loop inside, and its arithmetic is local. Its start is a
            // value of its own; one that takes its step or its next value from a name of the
            // program stays a value of that name, which has a gradient.
            let marks = self.known.get(&current[counter]).copied();
            if let Some((value, ..)) = marks.filter(|known| known.2 && step == 1) {
                let own = self.out.fresh();
                self.out.instrs.push(Instr::ConstI64(own, value));
                self.known.insert(own, (value, true, false));
                current[counter] = own;
            }
            self.env
                .extend(init_ids.iter().copied().zip(current.iter().copied()));
            let jump = self.run(body)?;
            // All next values are read before one of them is bound: `x = y; y = t`.
            // A jump names the values; a variable it does not name keeps its own.
            current = (live_vars.iter().zip(init_ids))
                .map(|((name, last), init)| match jump {
                    Some((_, live)) => live.iter().find(|(n, _)| n == name).map_or(init, |v| &v.1),
                    None => last,
                })
                .map(|id| self.at(*id))
                .collect();
            if matches!(jump, Some((true, _))) {
                break;
            }
            if self.known.get(&current[counter]).map(|known| known.0) != start.checked_add(step) {
                return Err(refuse(reason::NO_COUNTER));
            }
        }
        self.depth -= 1;
        // Outside of this loop the names mean what they meant before it.
        self.env = before;
        for (&exit, last) in exit_ids.iter().zip(current) {
            if self.depth > 0 {
                self.env.insert(exit, last);
                continue;
            }
            // The value after the loop, in the copy form that the lowering uses.
            let zero = self.out.fresh();
            self.out.instrs.push(Instr::ConstI64(zero, 0));
            self.out.instrs.push(Instr::BinOp {
                dst: exit,
                op: BinOp::Add,
                lhs: last,
                rhs: zero,
            });
        }
        Ok(())
    }

    fn run<'a>(&mut self, code: &'a [Instr]) -> Result<Jump<'a>, AutodiffError> {
        for instr in code {
            match instr {
                Instr::While { .. } => self.unroll(instr)?,
                Instr::Break { live } => return Ok(Some((true, live))),
                Instr::Continue { live } => return Ok(Some((false, live))),
                Instr::If { .. } => {
                    if let Some(jump) = self.branch(instr)? {
                        return Ok(Some(jump));
                    }
                }
                _ => self.copy(instr)?,
            }
        }
        Ok(None)
    }

    /// Whether each part of a condition is known, also one that `&&` or `||` skips.
    fn parts_known(&self, code: &[Instr], made: &mut BTreeSet<ValueId>) -> bool {
        code.iter().all(|instr| match instr {
            Instr::ConstI64(dst, _) => made.insert(*dst),
            Instr::BinOp { dst, lhs, rhs, .. } => {
                let known = |id| made.contains(id) || self.known.contains_key(&self.at(*id));
                let both = known(lhs) && known(rhs);
                made.insert(*dst);
                both
            }
            Instr::If { dst, .. } => {
                made.insert(*dst);
                let blocks = instr_bodies(instr);
                blocks.iter().all(|block| self.parts_known(block, made))
            }
            _ => false,
        })
    }

    /// Copy the branch that a condition known at compile time takes.
    fn branch<'a>(&mut self, instr: &'a Instr) -> Result<Jump<'a>, AutodiffError> {
        let Instr::If {
            cond_id,
            cond_instrs,
            then_instrs,
            then_result,
            else_instrs,
            else_result,
            dst,
            merges,
            ..
        } = instr
        else {
            return Err(refuse(reason::NO_RULE));
        };
        let known = self.parts_known(cond_instrs, &mut BTreeSet::new());
        if known {
            self.run(cond_instrs)?;
        }
        let cond = self.known.get(&self.at(*cond_id)).filter(|_| known);
        let Some(&(cond, ..)) = cond else {
            let arms = [then_instrs.as_slice(), else_instrs.as_slice()];
            return Err(refuse(reason::of_branch(arms)));
        };
        let (taken, result) = if cond != 0 {
            (then_instrs, then_result)
        } else {
            (else_instrs, else_result)
        };
        if let Some(jump) = self.run(taken)? {
            return Ok(Some(jump));
        }
        self.env.insert(*dst, self.at(*result));
        for &(merge, then_value, else_value) in merges {
            let value = self.at(if cond != 0 { then_value } else { else_value });
            self.env.insert(merge, value);
        }
        Ok(None)
    }

    /// Append `instr` with new values for what it defines and reads.
    fn copy(&mut self, instr: &Instr) -> Result<(), AutodiffError> {
        let mut copy = instr.clone();
        for_each_operand_mut(&mut copy, |id| {
            *id = self.env.get(id).copied().unwrap_or(*id)
        });
        let new = self.out.fresh();
        let dst = dst_mut(&mut copy).ok_or_else(|| refuse(reason::NO_RULE))?;
        self.env.insert(*dst, new);
        *dst = new;
        self.used += i64::from(self.depth > 0);
        if self.used > LIMIT {
            return Err(refuse(reason::TOO_MANY));
        }
        self.note(&mut copy);
        self.out.instrs.push(copy);
        Ok(())
    }

    /// Keep the number that `instr` makes, when it is known at compile time.
    fn note(&mut self, instr: &mut Instr) {
        let local = self.depth > 0;
        match *instr {
            Instr::ConstI64(dst, value) => _ = self.known.insert(dst, (value, local, true)),
            Instr::BinOp { dst, op, lhs, rhs } => {
                let (Some(&l), Some(&r)) = (self.known.get(&lhs), self.known.get(&rhs)) else {
                    return;
                };
                // Outside of a loop a number is a literal or a copy of one, `n + 0`.
                let copy = op == BinOp::Add && r.0 == 0;
                if !local && !copy {
                    return;
                }
                if let Some(value) = apply(op, l.0, r.0) {
                    let (local, literal) = (l.1 && r.1, copy && l.2 && r.2);
                    self.known.insert(dst, (value, local, literal));
                    // No gradient goes into an integer quotient, so it is worked out.
                    if op == BinOp::Div && local {
                        *instr = Instr::ConstI64(dst, value);
                    }
                }
            }
            _ => {}
        }
    }

    fn at(&self, id: ValueId) -> ValueId {
        self.env.get(&id).copied().unwrap_or(id)
    }
}

/// The value that an instruction defines, for each one that a copy can be made of.
/// The reverse pass refuses an index, a slice and a gather with their own names.
fn dst_mut(instr: &mut Instr) -> Option<&mut ValueId> {
    match instr {
        Instr::ConstI64(dst, ..) | Instr::ConstF64(dst, ..) | Instr::ConstTensor(dst, ..) => {
            Some(dst)
        }
        Instr::ConstDenseTensor { dst, .. }
        | Instr::BinOp { dst, .. }
        | Instr::Sum { dst, .. }
        | Instr::Mean { dst, .. }
        | Instr::Relu { dst, .. }
        | Instr::Reshape { dst, .. }
        | Instr::ExpandDims { dst, .. }
        | Instr::Squeeze { dst, .. }
        | Instr::Transpose { dst, .. }
        | Instr::Dot { dst, .. }
        | Instr::MatMul { dst, .. }
        | Instr::Conv2d { dst, .. }
        | Instr::Index { dst, .. }
        | Instr::Slice { dst, .. }
        | Instr::Gather { dst, .. } => Some(dst),
        _ => None,
    }
}

fn apply(op: BinOp, l: i64, r: i64) -> Option<i64> {
    match op {
        BinOp::Add => l.checked_add(r),
        BinOp::Sub => l.checked_sub(r),
        BinOp::Mul => l.checked_mul(r),
        BinOp::Div => l.checked_div(r),
        BinOp::Mod => l.checked_rem(r),
        BinOp::Lt => Some(i64::from(l < r)),
        BinOp::Le => Some(i64::from(l <= r)),
        BinOp::Gt => Some(i64::from(l > r)),
        BinOp::Ge => Some(i64::from(l >= r)),
        BinOp::Eq => Some(i64::from(l == r)),
        BinOp::Ne => Some(i64::from(l != r)),
        _ => None,
    }
}
