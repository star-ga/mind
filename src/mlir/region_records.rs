// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The records that the end of a `region` may free: a struct, a tuple, an enum value.
//!
//! Code after the region may read a record that leaves it: by a store in something older, by a
//! call, which may keep its arguments, by a `return`, or as the value of the region. A region that
//! has one such record frees none: that costs memory, never a value. A read of a field, a store
//! of a number, a comparison, and a store in a record of the same region let no record out.

use std::collections::BTreeMap;

use crate::ir::{BinOp, Instr, ValueId, instr_bodies};
use crate::opt::ir_canonical::for_each_operand;

/// A record and a byte offset in it; `None`: an offset that is not known here.
type Place = (ValueId, Option<i64>);

#[derive(Default)]
struct Records<'a> {
    consts: BTreeMap<ValueId, i64>,
    /// The values that are an address in a record.
    held: BTreeMap<ValueId, Place>,
    /// The fields that hold such an address.
    fields: BTreeMap<(ValueId, i64), Place>,
    /// The variables that the loop around the code carries.
    carried: Vec<&'a str>,
}

/// `made`, the records of the region `body` with the value `result`; none when one may leave it.
/// `carried`: the variables of the loop around the region, empty without one.
pub(super) fn freed<'a>(
    body: &[Instr],
    made: &'a [ValueId],
    result: ValueId,
    carried: Vec<&str>,
) -> &'a [ValueId] {
    let mut records = Records {
        held: made.iter().map(|&id| (id, (id, Some(0)))).collect(),
        carried,
        ..Records::default()
    };
    let leaves = body.iter().any(|instr| records.leaves(instr, false));
    if leaves || records.held.contains_key(&result) {
        return &[];
    }
    made
}

/// The bits that the intrinsic `name` moves: `__mind_load_i32` has the `kind` `__mind_load_i`.
fn bits(name: &str, kind: &str) -> Option<i64> {
    name.strip_prefix(kind)?.parse().ok()
}

impl<'a> Records<'a> {
    /// May a record leave the region by `instr`? `nested`: it may run never, or many times.
    fn leaves(&mut self, instr: &'a Instr, nested: bool) -> bool {
        match instr {
            // Its ids are its own.
            Instr::FnDef { .. } => return false,
            Instr::ConstI64(id, value) => {
                self.consts.insert(*id, *value);
            }
            Instr::BinOp { dst, op, lhs, rhs } => match op {
                BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne => {
                    return false;
                }
                BinOp::Add if !self.held.contains_key(rhs) => {
                    if let Some(&(record, at)) = self.held.get(lhs) {
                        let by = self.consts.get(rhs);
                        let at = at.zip(by).and_then(|(at, by)| at.checked_add(*by));
                        self.held.insert(*dst, (record, at));
                        return false;
                    }
                }
                _ => {}
            },
            Instr::Call {
                dst, name, args, ..
            } => match args[..] {
                [from] if self.held.contains_key(&from) => {
                    if let Some(bits) = bits(name, "__mind_load_i") {
                        return self.load(*dst, self.held[&from], bits / 8);
                    }
                }
                [to, value] if self.held.contains_key(&to) => {
                    if let Some(bits) = bits(name, "__mind_store_i") {
                        return self.store(self.held[&to], value, bits == 64 && !nested);
                    }
                }
                _ => {}
            },
            // The loop goes on with these values; a name that it does not carry ends here.
            Instr::Break { live } | Instr::Continue { live } => {
                return live.iter().any(|(name, id)| {
                    self.held.contains_key(id) && self.carried.contains(&name.as_str())
                });
            }
            _ => {}
        }
        let around = self.carried.clone();
        let mut out = Vec::new();
        match instr {
            Instr::While {
                live_vars,
                init_ids,
                ..
            } => {
                self.carried = live_vars.iter().map(|(name, _)| name.as_str()).collect();
                // In the loop such an id is the value of now, not the constant before it.
                for id in init_ids {
                    self.consts.remove(id);
                }
                out.extend(live_vars.iter().map(|(_, id)| *id));
            }
            Instr::If {
                then_result,
                else_result,
                ..
            } => out.extend([*then_result, *else_result]),
            _ => {}
        }
        for code in instr_bodies(instr) {
            if code.iter().any(|instr| self.leaves(instr, true)) {
                return true;
            }
        }
        self.carried = around;
        for_each_operand(instr, |id| out.push(id));
        out.iter().any(|id| self.held.contains_key(id))
    }

    /// `dst` is what the field at `place` holds. A part of an address is out of reach here.
    fn load(&mut self, dst: ValueId, (record, at): Place, bytes: i64) -> bool {
        let Some(at) = at else {
            return self.fields.keys().any(|(own, _)| *own == record);
        };
        let near = (record, at.saturating_sub(7))..(record, at.saturating_add(bytes));
        match self.fields.range(near).next() {
            None => false,
            Some((&(_, own), &inner)) if own == at && bytes == 8 => {
                self.held.insert(dst, inner);
                false
            }
            Some(_) => true,
        }
    }

    /// `whole`: the store replaces all that the field had.
    fn store(&mut self, (record, at): Place, value: ValueId, whole: bool) -> bool {
        let inner = self.held.get(&value).copied();
        match (inner, at) {
            (Some(inner), Some(at)) if whole => {
                self.fields.insert((record, at), inner);
                false
            }
            (None, Some(at)) if whole => {
                self.fields.remove(&(record, at));
                false
            }
            (inner, _) => inner.is_some(),
        }
    }
}
