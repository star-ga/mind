// Copyright 2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0.
// Part of the MIND project (Machine Intelligence Native Design).

//! The runtime calls of one `print`.
//!
//! A call evaluates its arguments from left to right and runs after them, so every argument of a
//! `print` has its value before the first byte is written. Where no argument behind the first
//! one can be seen to run, each value is made just before its bytes: the output is the same.

use crate::ast::Node;
use crate::eval::operand_order::run_once::seen;
use crate::eval::string_equality::print_text;
use crate::eval::unsigned::print_function;
use crate::ir::{BinOp, IRModule, Instr, ValueId};

/// `print(args)`; `value` lowers one argument. The result is the unit placeholder.
pub(super) fn lower(
    args: &[Node],
    ir: &mut IRModule,
    mut value: impl FnMut(&Node, &mut IRModule) -> ValueId,
) -> ValueId {
    let operand = |arg| print_text(arg).unwrap_or(arg);
    let mut early = Vec::new();
    if args.iter().skip(1).any(|arg| seen(operand(arg))) {
        early.extend(args.iter().map(|arg| value(operand(arg), ir)));
    }
    let mut early = early.into_iter();
    for arg in args {
        let id = early.next().unwrap_or_else(|| value(operand(arg), ir));
        if print_text(arg).is_some() {
            text(id, ir);
        } else {
            // One number for each line.
            call(&print_function(arg), vec![id], ir);
            call("printNewline", vec![], ir);
        }
    }
    constant(0, ir)
}

/// The operand itself behind the mark that says it is a text. A value that runs before the `print`
/// goes into a `let`, and the mark stays with the name.
pub(in crate::eval) fn operand_mut(arg: &mut Node) -> &mut Node {
    if print_text(arg).is_none() {
        return arg;
    }
    match arg {
        Node::Call { args, .. } => &mut args[0],
        whole => whole,
    }
}

/// The bytes of the text `record`, `{ addr, len, cap }`, with no line end. No pointer bits reach
/// the output.
fn text(record: ValueId, ir: &mut IRModule) {
    let address = call("__mind_load_i64", vec![record], ir);
    let offset = constant(8, ir);
    let place = ir.fresh();
    ir.instrs.push(Instr::BinOp {
        dst: place,
        op: BinOp::Add,
        lhs: record,
        rhs: offset,
    });
    let length = call("__mind_load_i64", vec![place], ir);
    call("print_bytes", vec![address, length], ir);
}

fn constant(value: i64, ir: &mut IRModule) -> ValueId {
    let id = ir.fresh();
    ir.instrs.push(Instr::ConstI64(id, value));
    id
}

fn call(name: &str, args: Vec<ValueId>, ir: &mut IRModule) -> ValueId {
    let id = ir.fresh();
    ir.instrs
        .push(Instr::legacy_call(id, name.to_string(), args));
    id
}
