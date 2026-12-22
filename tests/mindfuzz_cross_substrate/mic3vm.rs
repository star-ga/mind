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

/// The `std.vec` calls that an `array<i64>` literal, `.push(x)`, `.length` and `a[i]` lower to.
const VEC_CALLS: [&str; 4] = ["vec_new", "vec_push", "vec_len", "vec_get"];

/// The first `std.vec` handle, far from a program value: a plain integer is never a handle.
const FIRST_HANDLE: i64 = 1 << 40;

/// The `std.vec` runs of one evaluation. A handle names one run for the whole evaluation:
/// `vec_push` grows that run in place and returns the same handle, as the compiled runtime
/// does (`tests/array_alias_push_run.rs`), so an alias taken before the push reads the
/// grown run.
#[derive(Default)]
struct Runs(Vec<Vec<i64>>);

impl Runs {
    /// Run one of [`VEC_CALLS`]. A wrong arity, a value that is no handle and an index
    /// outside the run are errors.
    fn call(&mut self, name: &str, args: &[i64]) -> Result<i64, String> {
        let bad = || format!("mic@3-VM: bad std.vec call {name}{args:?}");
        if name == "vec_new" && args.is_empty() {
            self.0.push(Vec::new());
            return Ok(FIRST_HANDLE + self.0.len() as i64 - 1);
        }
        let (&handle, rest) = args.split_first().ok_or_else(bad)?;
        let run = usize::try_from(handle.wrapping_sub(FIRST_HANDLE))
            .ok()
            .and_then(|k| self.0.get_mut(k))
            .ok_or_else(bad)?;
        match (name, rest) {
            ("vec_push", &[value]) => {
                run.push(value);
                Ok(handle)
            }
            ("vec_len", &[]) => Ok(run.len() as i64),
            ("vec_get", &[i]) => usize::try_from(i)
                .ok()
                .and_then(|i| run.get(i).copied())
                .ok_or_else(bad),
            _ => Err(bad()),
        }
    }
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
                match exec_seq(body, &mut env, &[arg], &mut Runs::default())? {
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
fn exec_seq(
    instrs: &[Instr],
    env: &mut HashMap<usize, i64>,
    args: &[i64],
    runs: &mut Runs,
) -> Result<Flow, String> {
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
            Instr::Call {
                dst,
                name,
                args: operands,
                ..
            } if VEC_CALLS.contains(&name.as_str()) => {
                let operands = operands
                    .iter()
                    .map(|v| get(env, *v))
                    .collect::<Result<Vec<_>, _>>()?;
                env.insert(dst.0, runs.call(name, &operands)?);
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
                    match exec_seq(cond_instrs, env, args, runs)? {
                        Flow::Fall => {}
                        other => return Ok(other),
                    }
                    if get(env, *cond_id)? == 0 {
                        break;
                    }
                    match exec_seq(body, env, args, runs)? {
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
            Instr::Region { body, .. } => match exec_seq(body, env, args, runs)? {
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
                match exec_seq(cond_instrs, env, args, runs)? {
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
                match exec_seq(branch, env, args, runs)? {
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

#[test]
fn a_vec_handle_names_one_run_and_a_bad_call_is_an_error() {
    let mut runs = Runs::default();
    let a = runs.call("vec_new", &[]).unwrap();
    let other = runs.call("vec_new", &[]).unwrap();
    assert_ne!(a, other, "each vec_new is a run of its own");
    assert_eq!(
        runs.call("vec_push", &[a, 7]),
        Ok(a),
        "push keeps the handle"
    );
    assert_eq!(runs.call("vec_len", &[a]), Ok(1));
    assert_eq!(runs.call("vec_len", &[other]), Ok(0));
    assert_eq!(runs.call("vec_get", &[a, 0]), Ok(7));
    let bad: [(&str, &[i64]); 5] = [
        ("vec_get", &[a, 1]),
        ("vec_get", &[a, -1]),
        ("vec_len", &[5]),
        ("vec_push", &[a]),
        ("vec_new", &[1]),
    ];
    for (name, args) in bad {
        assert!(runs.call(name, args).is_err(), "{name}{args:?} must fail");
    }
}
