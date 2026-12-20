// Copyright 2025 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! Oracle 3 of the differential determinism fuzzer — the mic@3 bytecode VM.
//!
//! Moved out of `tests/mindfuzz_cross_substrate.rs` unchanged (one level of
//! indentation removed) so that file does not grow when the cross-engine legs
//! land. Included there as `mod mic3vm;` under the same `linux` + `std-surface`
//! cfg the module always carried.

use libmind::ir::{BinOp, IRModule, Instr, ValueId};
use std::collections::HashMap;

/// Control-flow signal threaded out of an instruction sequence. `Return`
/// unwinds to the enclosing fn; `Continue`/`Break` unwind to the enclosing
/// `While` carrying the loop-control `live` snapshot (`name -> value`)
/// captured at the `continue`/`break` site — exactly the SSA snapshot the
/// lowering forwards to the `^while_header` / `^while_after` block-args. This
/// is what lets the VM execute the range-`for`/`continue` desugar: the loop
/// step spliced before each `continue` runs, and its post-step carried
/// values reach the header via this snapshot.
enum Flow {
    /// Fell off the end of the sequence normally.
    Fall,
    /// A `Return` was hit; carries the returned value.
    Return(i64),
    /// A `continue` was hit; carries the resolved `name -> value` snapshot.
    Continue(Vec<(String, i64)>),
    /// A `break` was hit; carries the resolved `name -> value` snapshot.
    Break(Vec<(String, i64)>),
}

/// Look up `fname` in the parsed module and evaluate it at `arg`.
pub fn eval_fn(module: &IRModule, fname: &str, arg: i64) -> Result<i64, String> {
    for instr in &module.instrs {
        if let Instr::FnDef {
            name, body, ret_id, ..
        } = instr
        {
            if name == fname {
                let mut env: HashMap<usize, i64> = HashMap::new();
                match exec_seq(body, &mut env, &[arg])? {
                    Flow::Return(v) => return Ok(v),
                    Flow::Fall => {
                        // No explicit `Return` hit — fall back to ret_id.
                        if let Some(rid) = ret_id {
                            return get(&env, *rid);
                        }
                        return Err("mic@3-VM: fn reached end with no return".into());
                    }
                    Flow::Continue(_) | Flow::Break(_) => {
                        return Err("mic@3-VM: continue/break escaped to fn top level (no \
                             enclosing loop) — a lowering bug"
                            .into());
                    }
                }
            }
        }
    }
    Err(format!("mic@3-VM: fn `{fname}` not found in module"))
}

fn get(env: &HashMap<usize, i64>, v: ValueId) -> Result<i64, String> {
    env.get(&v.0)
        .copied()
        .ok_or_else(|| format!("mic@3-VM: unbound value %{}", v.0))
}

/// Resolve a loop-control `live` snapshot (`name -> ValueId`) to concrete
/// `name -> value` pairs against the current env.
fn resolve_live(
    live: &[(String, ValueId)],
    env: &HashMap<usize, i64>,
) -> Result<Vec<(String, i64)>, String> {
    live.iter()
        .map(|(n, v)| Ok((n.clone(), get(env, *v)?)))
        .collect()
}

/// The next carried value for loop-carried var `name`, taken from a
/// `continue`/`break` snapshot. The snapshot is captured from the full
/// in-scope env, so every loop-carried name is present; a miss is a real
/// lowering inconsistency and is surfaced loudly.
fn from_snapshot(snap: &[(String, i64)], name: &str) -> Result<i64, String> {
    snap.iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| *v)
        .ok_or_else(|| {
            format!("mic@3-VM: loop-carried var `{name}` missing from continue/break snapshot")
        })
}

/// Execute a straight-line instruction sequence, threading the SSA env.
/// Returns the control-flow `Flow` that terminated the sequence.
fn exec_seq(instrs: &[Instr], env: &mut HashMap<usize, i64>, args: &[i64]) -> Result<Flow, String> {
    for instr in instrs {
        match instr {
            Instr::Param { dst, index, .. } => {
                let a = *args
                    .get(*index)
                    .ok_or_else(|| format!("mic@3-VM: param index {index} out of range"))?;
                env.insert(dst.0, a);
            }
            Instr::ConstI64(dst, val) => {
                env.insert(dst.0, *val);
            }
            Instr::BinOp { dst, op, lhs, rhs } => {
                let l = get(env, *lhs)?;
                let r = get(env, *rhs)?;
                env.insert(dst.0, apply(*op, l, r)?);
            }
            Instr::Return { value } => {
                return Ok(Flow::Return(match value {
                    Some(v) => get(env, *v)?,
                    None => 0,
                }));
            }
            // `continue` / `break` unwind to the enclosing `While`, carrying
            // the live snapshot resolved to concrete values.
            Instr::Continue { live } => {
                return Ok(Flow::Continue(resolve_live(live, env)?));
            }
            Instr::Break { live } => {
                return Ok(Flow::Break(resolve_live(live, env)?));
            }
            Instr::While {
                cond_id,
                cond_instrs,
                body,
                live_vars,
                init_ids,
                exit_ids,
                ..
            } => {
                // Loop-carried values live in the `init_ids` SSA slots; each
                // iteration re-binds those slots to the current carried value,
                // re-evaluates the condition, runs the body, and captures the
                // next carried value from EITHER the post-body `live_vars` ids
                // (fall-through back-edge) OR the `continue`/`break` snapshot
                // (early control flow) — the latter is what makes the
                // range-`for`/`continue` desugar execute correctly here.
                let mut carried: Vec<i64> = init_ids
                    .iter()
                    .map(|id| get(env, *id))
                    .collect::<Result<_, _>>()?;
                // Defensive runaway guard: a correct generated loop runs
                // <=12 iterations. If a BROKEN lowering ever made the VM's
                // loop-carried snapshot fail to advance, this converts an
                // otherwise-silent hang into a crisp differential failure
                // (the value never reaches the oracle) instead of a timeout.
                let mut guard_iters = 0u64;
                loop {
                    guard_iters += 1;
                    if guard_iters > 1_000_000 {
                        return Err("mic@3-VM: While exceeded 1e6 iterations — a \
                             non-advancing loop-carried value (lowering bug)"
                            .into());
                    }
                    for (k, id) in init_ids.iter().enumerate() {
                        env.insert(id.0, carried[k]);
                    }
                    match exec_seq(cond_instrs, env, args)? {
                        Flow::Fall => {}
                        other => return Ok(other),
                    }
                    if get(env, *cond_id)? == 0 {
                        break;
                    }
                    match exec_seq(body, env, args)? {
                        Flow::Fall => {
                            for (k, (_, post)) in live_vars.iter().enumerate() {
                                carried[k] = get(env, *post)?;
                            }
                        }
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        // `continue`: adopt the snapshot's carried values and
                        // re-test the header (the counter step spliced before
                        // the `continue` is already reflected in the snapshot).
                        Flow::Continue(snap) => {
                            for (k, (name, _)) in live_vars.iter().enumerate() {
                                carried[k] = from_snapshot(&snap, name)?;
                            }
                        }
                        // `break`: adopt the snapshot's carried values and exit.
                        Flow::Break(snap) => {
                            for (k, (name, _)) in live_vars.iter().enumerate() {
                                carried[k] = from_snapshot(&snap, name)?;
                            }
                            break;
                        }
                    }
                }
                // Post-loop references use the `exit_ids` SSA slots.
                for (k, eid) in exit_ids.iter().enumerate() {
                    env.insert(eid.0, carried[k]);
                }
            }
            // A `region { … }` lowers to a transparent block in the IR: its
            // body executes inline in the same SSA env and its `result` id is
            // the last body value (already bound). A `continue`/`break`/
            // `return` inside it must propagate OUT — that is precisely the
            // `descend_for_continue` `Region` arm this fuzzer now exercises.
            Instr::Region { body, .. } => match exec_seq(body, env, args)? {
                Flow::Fall => {}
                other => return Ok(other),
            },
            Instr::If {
                cond_id,
                cond_instrs,
                then_instrs,
                then_result,
                else_instrs,
                else_result,
                dst,
                merges,
                ..
            } => {
                match exec_seq(cond_instrs, env, args)? {
                    Flow::Fall => {}
                    other => return Ok(other),
                }
                // Evaluate only the taken branch (matches the ELF `scf.if`,
                // and keeps an untaken branch's arithmetic from being run).
                // A `continue`/`break`/`return` inside the taken branch
                // propagates OUT (never falls through to the branch result
                // or the merge rebind — exactly the desugared `continue`).
                let taken = get(env, *cond_id)? != 0;
                let (branch, result) = if taken {
                    (then_instrs, then_result)
                } else {
                    (else_instrs, else_result)
                };
                match exec_seq(branch, env, args)? {
                    Flow::Fall => {
                        let r = get(env, *result)?;
                        env.insert(dst.0, r);
                        // Apply the F2 merge phis: each OUTER variable
                        // reassigned in either branch is rebound after the
                        // if to the value from the TAKEN branch. The
                        // desugared `for`-`continue` step (`i = i + 1`
                        // spliced inside the then-branch) creates such a
                        // merge, so the tail increment / next cond re-test
                        // must read the merged id, not an unbound branch id.
                        for (merge_id, then_val, else_val) in merges.iter() {
                            let v = get(env, if taken { *then_val } else { *else_val })?;
                            env.insert(merge_id.0, v);
                        }
                    }
                    other => return Ok(other),
                }
            }
            other => {
                return Err(format!(
                    "mic@3-VM: instruction outside the generated subset: {other:?}"
                ));
            }
        }
    }
    Ok(Flow::Fall)
}

fn apply(op: BinOp, l: i64, r: i64) -> Result<i64, String> {
    Ok(match op {
        BinOp::Add => l.wrapping_add(r),
        BinOp::Sub => l.wrapping_sub(r),
        BinOp::Mul => l.wrapping_mul(r),
        BinOp::Div => l.wrapping_div(r),
        BinOp::Mod => l.wrapping_rem(r),
        BinOp::Lt => (l < r) as i64,
        BinOp::Le => (l <= r) as i64,
        BinOp::Gt => (l > r) as i64,
        BinOp::Ge => (l >= r) as i64,
        BinOp::Eq => (l == r) as i64,
        BinOp::Ne => (l != r) as i64,
        BinOp::BitAnd => l & r,
        BinOp::BitOr => l | r,
        BinOp::BitXor => l ^ r,
        BinOp::Shl => l.wrapping_shl((r as u64 & 63) as u32),
        BinOp::Shr => l.wrapping_shr((r as u64 & 63) as u32),
    })
}
