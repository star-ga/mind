// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.

//! The entry of an executable whose module has no `fn main`, and the values of a module that
//! has one.

#[cfg(feature = "std-surface")]
use super::{IRModule, Instr, LoweringContext, ShapeDim, Unit, ValueKind};

/// Is `instr` a constant tensor with a size that only a name gives, in a unit that does not have
/// the values of its module (a library, or a program with a `fn main`)? Then no text needs the
/// size, and the type of the tensor is all that the values behind it read.
#[cfg(feature = "std-surface")]
pub(super) fn unwritten(
    ctx: &mut LoweringContext,
    module: &IRModule,
    unit: Unit,
    instr: &Instr,
) -> bool {
    let Instr::ConstTensor(id, dtype, shape, _) = instr else {
        return false;
    };
    let main = |f: &Instr| matches!(f, Instr::FnDef { name, .. } if name == "main");
    let named = shape.iter().any(|size| matches!(size, ShapeDim::Sym(_)));
    if !named || unit != Unit::Library && !module.instrs.iter().any(main) {
        return false;
    }
    let (dtype, shape) = (dtype.clone(), shape.clone());
    ctx.values.insert(*id, ValueKind::Tensor { dtype, shape });
    true
}

const RETURN: &str = "    return ";

/// The C start-up calls `main` with no room for a result that does not fit in
/// the registers: four or more integer results go through a pointer that it
/// does not pass, and the program faults before it starts. Such an entry
/// returns the last value only, which is the value of the program.
pub(super) fn one_result(body: &mut String, types: &mut Vec<String>) {
    let integers = types.iter().filter(|t| t.starts_with('i')).count();
    let Some(last) = types.last().filter(|t| integers >= 4 && t.starts_with('i')) else {
        return;
    };
    let Some(at) = body.rfind(RETURN) else {
        return;
    };
    let values = body[at + RETURN.len()..].split(" : ").next();
    let Some(value) = values.and_then(|list| list.rsplit(", ").next()) else {
        return;
    };
    let line = format!("{RETURN}{value} : {last}\n");
    let last = last.clone();
    body.truncate(at);
    body.push_str(&line);
    *types = vec![last];
}
